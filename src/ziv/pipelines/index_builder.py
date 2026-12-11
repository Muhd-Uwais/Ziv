"""Index building pipeline for Ziv — file discovery, chunking, caching, and FAISS."""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
import requests
from rich import box
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from ziv.api.process_manager import get_server_url
from ziv.core.chunker import Chunk, chunk_directory
from ziv.core.file_loader import load_files_from_directory
from ziv.core.vector_store import ID_MAP_FILENAME, build_and_save
from ziv.utils.cli_utils import console, print_warning
from ziv.utils.config_utils import index_config
from ziv.utils.errors import (
    ZivError,
    ZivIndexNotFoundError,
    ZivServerUnavailable,
)

if TYPE_CHECKING:
    from ziv.benchmark.telemetry import TelemetryCollector

logger = logging.getLogger(__name__)

HEALTH_TIMEOUT_SEC = 2.0
ENCODE_TIMEOUT = (10.0, 120.0)


@dataclass(frozen=True)
class IndexBuildResult:
    """Summary metrics returned after building a semantic search index."""

    root_path: Path
    output_dir: Path
    model_name: str
    dim: int
    total_files: int
    total_chunks: int
    cached_chunks: int
    embedded_chunks: int
    indexed_vectors: int
    elapsed_sec: float


def _make_progress() -> Progress:
    """Return a consistent Rich progress bar with spinner and elapsed/remaining time."""
    return Progress(
        SpinnerColumn(spinner_name="dots", style="bold cyan"),
        TextColumn("{task.description}", justify="left"),
        BarColumn(bar_width=35, style="cyan", complete_style="bold green"),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
        expand=False,
    )


class BuildIndex:
    """Orchestrates codebase indexing: load -> chunk -> cache -> embed -> FAISS."""

    def __init__(
        self,
        dim: int | None = None,
        telemetry: TelemetryCollector | None = None,
    ) -> None:
        self.dim: int | None = dim
        self.model_name: str = "unknown"
        self.api_link: str | None = get_server_url()
        self.telemetry: TelemetryCollector | None = telemetry

    # ==== Telemetry Helpers ====================

    def _stage(self, name: str) -> AbstractContextManager[Any]:
        """Enter a telemetry stage if a collector is attached."""
        if self.telemetry is not None:
            return self.telemetry.stage(name)
        return nullcontext()

    # ==== Server Verification ====================

    def _verify_server(self) -> None:
        """Ensure the background embedding server is running and sync active model metadata."""
        if self.api_link is None:
            self.api_link = get_server_url()

        if self.api_link is None:
            logger.error(
                "Index build aborted: no active embedding server found.")
            raise ZivServerUnavailable("Embedding server is not running.")

        health_url = f"{self.api_link.rstrip('/')}/health"
        try:
            response = requests.get(health_url, timeout=HEALTH_TIMEOUT_SEC)
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            logger.error(
                "Embedding server health check failed at %s: %s", health_url, exc)
            raise ZivServerUnavailable(
                f"Embedding server is unreachable at {self.api_link}."
            ) from exc

        model_status = payload.get("model_status")
        if model_status != "Ready":
            logger.warning(
                "Server reachable, but model status is '%s'.", model_status)
            raise ZivServerUnavailable(
                f"Embedding server model is not ready (status: {model_status})."
            )

        server_model = payload.get("model_name")
        server_dim = payload.get("model_dim")

        if server_model:
            self.model_name = str(server_model)

        if isinstance(server_dim, int) and server_dim > 0:
            if self.dim is not None and self.dim != server_dim:
                raise ZivError(
                    f"Dimension mismatch: BuildIndex configured with dim={self.dim}, "
                    f"but active server model '{self.model_name}' uses dim={server_dim}."
                )
            self.dim = server_dim
        elif self.dim is None:
            self.dim = 768

        logger.debug(
            "Connected to embedding server at %s (model=%s, dim=%d)",
            self.api_link,
            self.model_name,
            self.dim,
        )

    # ==== Cache Persistence & Model-Switch Detection ====================

    def _default_manifest(self) -> dict[str, Any]:
        return {
            "dtype": "float32",
            "model": self.model_name,
            "dim": self.dim,
            "items": {},
        }

    @staticmethod
    def _read_previous_index_meta(out_path: Path) -> tuple[str | None, int | None]:
        """Read model and dim from an existing id_map.json if present."""
        id_map_path = out_path / ID_MAP_FILENAME
        if not id_map_path.exists():
            return None, None
        try:
            raw = json.loads(id_map_path.read_text(encoding="utf-8"))
            meta = raw.get("_meta", {})
            prev_model = str(meta.get("model") or "") or None
            prev_dim = int(meta["dim"]) if meta.get("dim") else None
            return prev_model, prev_dim
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            return None, None

    def _load_cache(
        self,
        out_path: Path,
        manifest_path: Path,
        embeddings_path: Path,
    ) -> tuple[dict[str, Any], np.ndarray, str | None]:
        """
        Load and validate cached manifest and embeddings.

        If the active server model or dimension differs from the cached embeddings
        or existing index, discards the cache so all chunks are re-embedded cleanly.
        Returns (manifest, embeddings, invalidation_reason).
        """
        assert self.dim is not None
        empty_embeddings = np.empty((0, self.dim), dtype=np.float32)

        # Guard against switching models since the last index build
        prev_model, prev_dim = self._read_previous_index_meta(out_path)
        if prev_dim is not None and prev_dim != self.dim:
            reason = (
                f"Index dimension changed ({prev_dim}d -> {self.dim}d); "
                "discarding cache for full rebuild."
            )
            logger.warning(reason)
            return self._default_manifest(), empty_embeddings, reason

        if (
            prev_model
            and self.model_name != "unknown"
            and prev_model != self.model_name
        ):
            reason = (
                f"Embedding model switched ('{prev_model}' -> '{self.model_name}'); "
                "discarding cache for full rebuild."
            )
            logger.warning(reason)
            return self._default_manifest(), empty_embeddings, reason

        if not manifest_path.exists() or not embeddings_path.exists():
            logger.debug(
                "No complete embedding cache found; starting fresh cache.")
            return self._default_manifest(), empty_embeddings, None

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            embeddings = np.load(embeddings_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            reason = f"Corrupt embedding cache ({exc}); rebuilding full cache."
            logger.warning(reason)
            return self._default_manifest(), empty_embeddings, reason

        if not isinstance(manifest, dict) or not isinstance(manifest.get("items"), dict):
            reason = "Malformed cache manifest structure; rebuilding full cache."
            logger.warning(reason)
            return self._default_manifest(), empty_embeddings, reason

        cached_dim = manifest.get("dim")
        cached_model = manifest.get("model")

        if cached_dim != self.dim:
            reason = (
                f"Cache dimension mismatch ({cached_dim}d -> {self.dim}d); "
                "discarding cache for full rebuild."
            )
            logger.warning(reason)
            return self._default_manifest(), empty_embeddings, reason

        if (
            cached_model
            and self.model_name != "unknown"
            and cached_model != self.model_name
        ):
            reason = (
                f"Cache model mismatch ('{cached_model}' -> '{self.model_name}'); "
                "discarding cache for full rebuild."
            )
            logger.warning(reason)
            return self._default_manifest(), empty_embeddings, reason

        if embeddings.ndim != 2 or embeddings.shape[1] != self.dim:
            reason = (
                f"Cached embeddings shape {embeddings.shape} incompatible with {self.dim}d; "
                "rebuilding full cache."
            )
            logger.warning(reason)
            return self._default_manifest(), empty_embeddings, reason

        return manifest, embeddings.astype(np.float32, copy=False), None

    def _save_manifest(self, manifest_path: Path, manifest: dict[str, Any]) -> None:
        """Atomically persist the cache manifest to disk."""
        temp_path = manifest_path.with_suffix(".tmp")
        temp_path.write_text(
            json.dumps(manifest, indent=4, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(manifest_path)

    def _save_embeddings(self, embeddings_path: Path, embeddings: np.ndarray) -> None:
        """Atomically persist the float32 embedding matrix to disk."""
        temp_path = embeddings_path.with_name(
            f"{embeddings_path.stem}.tmp.npy")
        np.save(temp_path, embeddings.astype(np.float32, copy=False))
        temp_path.replace(embeddings_path)

    # ==== Embedding Generation ====================

    @staticmethod
    def _batched(items: list[Chunk], batch_size: int) -> Iterator[list[str]]:
        """Yield batches of chunk text strings."""
        for i in range(0, len(items), batch_size):
            yield [item["content"] for item in items[i: i + batch_size]]

    def _embed_chunks(
        self,
        chunks: list[Chunk],
        batch_size: int,
        progress: Progress | None = None,
        task_id: TaskID | None = None,
    ) -> np.ndarray:
        """Send chunk batches to the local embedding server and return a float32 matrix."""
        assert self.dim is not None
        if not chunks:
            return np.empty((0, self.dim), dtype=np.float32)

        if self.api_link is None:
            raise ZivServerUnavailable("Embedding server URL is unavailable.")

        encode_url = f"{self.api_link.rstrip('/')}/encode-chunks"
        output = np.empty((len(chunks), self.dim), dtype=np.float32)
        idx = 0

        try:
            for batch in self._batched(chunks, batch_size):
                response = requests.post(
                    encode_url,
                    json={"chunks": batch},
                    timeout=ENCODE_TIMEOUT,
                )
                response.raise_for_status()
                batch_embeddings = np.asarray(
                    response.json(), dtype=np.float32)

                if batch_embeddings.ndim != 2 or batch_embeddings.shape != (len(batch), self.dim):
                    raise ZivError(
                        f"Unexpected embedding shape {batch_embeddings.shape} "
                        f"(expected ({len(batch)}, {self.dim}))."
                    )

                count = len(batch_embeddings)
                output[idx: idx + count] = batch_embeddings
                idx += count

                if progress is not None and task_id is not None:
                    progress.advance(task_id, 1)

            return output

        except requests.ConnectionError as exc:
            logger.error(
                "Lost connection to embedding server during indexing: %s", exc)
            raise ZivServerUnavailable(
                "Lost connection to the embedding server while encoding chunks."
            ) from exc
        except requests.Timeout as exc:
            logger.error("Embedding request timed out after %ss",
                         ENCODE_TIMEOUT[1])
            raise ZivError(
                "Embedding server timed out. Try lowering --batch-size."
            ) from exc
        except requests.HTTPError as exc:
            detail = ""
            if exc.response is not None:
                detail = f" (HTTP {exc.response.status_code}: {exc.response.text})"
            logger.error("Embedding server returned an error%s", detail)
            raise ZivError(f"Embedding request failed{detail}") from exc

    # ==== Pipeline Entry Point ====================

    def build_index(
        self,
        root_path: str | Path,
        output_dir: str | Path = ".ziv",
        extensions: set[str] | None = None,
        batch_size: int = 32,
    ) -> IndexBuildResult | None:
        """
        Build or update the semantic index of a codebase.

        Discovers source files, splits them into overlapping chunks, reuses cached
        embeddings when the model matches (or performs a full re-embed on model switch),
        builds a FAISS index, and updates index_config.json.
        """
        if extensions is None:
            extensions = {".py"}

        self._verify_server()
        assert self.dim is not None

        start_time = time.monotonic()
        root = Path(root_path).resolve()
        out_path = Path(output_dir)

        logger.info(
            "Starting index build (root=%s, output=%s, model=%s, dim=%d, batch_size=%d)",
            root,
            out_path,
            self.model_name,
            self.dim,
            batch_size,
        )

        console.print(
            Panel(
                f"[bold cyan]ziv[/bold cyan]  ·  Building codebase index\n"
                f"[dim]Target:[/dim] {root}\n"
                f"[dim]Model:[/dim]  [cyan]{self.model_name}[/cyan] ([yellow]{self.dim}d[/yellow])",
                border_style="cyan",
                box=box.ROUNDED,
                padding=(0, 2),
                expand=False,
            )
        )

        with _make_progress() as progress:
            # ── 1. Scan files ────────────────────────────────────────────────
            scan_task = progress.add_task(
                "[cyan]Scanning files...", total=None)
            with self._stage("file_loading"):
                try:
                    files = load_files_from_directory(root, extensions)
                except ValueError as exc:
                    raise ZivError(str(exc)) from exc

            if self.telemetry is not None:
                self.telemetry.total_files(len(files))

            progress.update(
                scan_task,
                description=f"[green]✔ Found {len(files)} file(s)[/green]",
                total=1,
                completed=1,
            )

            # ── 2. Chunk files ───────────────────────────────────────────────
            chunk_task = progress.add_task(
                "[cyan]Chunking files...", total=None)
            with self._stage("chunking"):
                all_chunks = chunk_directory(files)

            if self.telemetry is not None:
                self.telemetry.total_chunks = len(all_chunks)

            progress.update(
                chunk_task,
                description=f"[green]✔ Created {len(all_chunks)} chunk(s)[/green]",
                total=1,
                completed=1,
            )

            if not all_chunks:
                print_warning(
                    f"No indexable source chunks found under [cyan]{root}[/cyan].",
                    title="Nothing to Index",
                    hint="Verify the directory path or supported file extensions.",
                )
                return None

            # ── 3. Cache inspection (invalidates automatically on model switch)
            cache_task = progress.add_task(
                "[cyan]Checking embedding cache...", total=None)
            cache_dir = out_path / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)

            manifest_path = cache_dir / "cache_manifest.json"
            embeddings_path = cache_dir / "embeddings.npy"

            manifest, embeddings, reset_reason = self._load_cache(
                out_path, manifest_path, embeddings_path
            )

            new_chunks = [c for c in all_chunks if c["id"]
                          not in manifest["items"]]
            cached_count = len(all_chunks) - len(new_chunks)

            if reset_reason:
                progress.update(
                    cache_task,
                    description=(
                        f"[yellow]⚠ Full re-index[/yellow] "
                        f"[dim](model switched — embedding all {len(new_chunks)} chunks)[/dim]"
                    ),
                    total=1,
                    completed=1,
                )
            else:
                progress.update(
                    cache_task,
                    description=(
                        f"[green]✔ Cache checked[/green] "
                        f"[dim]({cached_count} hit · {len(new_chunks)} new)[/dim]"
                    ),
                    total=1,
                    completed=1,
                )

            logger.info(
                "Cache inspection: %d hit(s), %d chunk(s) to embed (reset=%s).",
                cached_count,
                len(new_chunks),
                bool(reset_reason),
            )

            # ── 4. Embed new chunks ──────────────────────────────────────────
            with self._stage("embeddings and save cache"):
                if new_chunks:
                    num_batches = math.ceil(len(new_chunks) / batch_size)
                    embed_task = progress.add_task(
                        f"[cyan]Embedding [bold white]{len(new_chunks)}[/bold white] chunk(s)...",
                        total=num_batches,
                    )

                    new_embeddings = self._embed_chunks(
                        new_chunks, batch_size, progress, embed_task
                    )

                    progress.update(
                        embed_task,
                        description=f"[green]✔ Embedded {len(new_chunks)} chunk(s)[/green]",
                    )

                    start_row = len(embeddings) if embeddings.size > 0 else 0
                    for i, chunk in enumerate(new_chunks):
                        manifest["items"][chunk["id"]] = {"row": start_row + i}
                    manifest["model"] = self.model_name
                    manifest["dim"] = self.dim

                    if embeddings.size == 0:
                        embeddings = new_embeddings
                    else:
                        embeddings = np.concatenate(
                            [embeddings, new_embeddings], axis=0
                        ).astype(np.float32, copy=False)

                    self._save_manifest(manifest_path, manifest)
                    self._save_embeddings(embeddings_path, embeddings)
                    logger.debug(
                        "Saved updated embedding cache to %s", cache_dir)
                else:
                    skip_task = progress.add_task(
                        "[dim]✔ All chunks cached — skipping embedding[/dim]",
                        total=1,
                    )
                    progress.advance(skip_task)

            # ── 5. Build FAISS index ─────────────────────────────────────────
            with self._stage("save_index"):
                faiss_task = progress.add_task(
                    "[cyan]Building FAISS index...", total=None)

                valid_indices: list[int] = []
                metadata: list[dict[str, Any]] = []

                for chunk in all_chunks:
                    item = manifest["items"].get(chunk["id"])
                    if item is None or item["row"] >= len(embeddings):
                        logger.warning(
                            "Missing or out-of-range embedding for chunk %s; skipping.",
                            chunk["id"],
                        )
                        continue

                    valid_indices.append(item["row"])
                    metadata.append(
                        {
                            "id": chunk["id"],
                            "file_path": chunk["file_path"],
                            "start_line": chunk["start_line"],
                            "end_line": chunk["end_line"],
                            "content": chunk["content"],
                            "embedding_index": len(valid_indices) - 1,
                        }
                    )

                if not valid_indices:
                    raise ZivError(
                        "No valid vectors remained after cache lookup. "
                        f"Delete '{cache_dir}' and re-run 'ziv build-index'."
                    )

                final_embeddings = embeddings[valid_indices].astype(
                    np.float32, copy=False)
                build_and_save(
                    final_embeddings,
                    metadata,
                    self.model_name,
                    self.dim,
                    out_path,
                )

                progress.update(
                    faiss_task,
                    description=(
                        f"[green]✔ FAISS index ready[/green] "
                        f"[dim]({len(valid_indices)} vectors)[/dim]"
                    ),
                    total=1,
                    completed=1,
                )

        # ── 6. Persist project index metadata ────────────────────────────────
        try:
            index_config(
                model=self.model_name,
                dim=self.dim,
                chunk_count=len(valid_indices),
                file_count=len(files),
            )
        except ZivIndexNotFoundError as exc:
            logger.debug("Skipped writing project index_config.json: %s", exc)

        # ── 7. Summary output ────────────────────────────────────────────────
        elapsed = time.monotonic() - start_time

        summary = Table(show_header=False, box=None, padding=(0, 2))
        summary.add_column(style="bold dim")
        summary.add_column(style="bold white")
        summary.add_row(
            "Model", f"[cyan]{self.model_name}[/cyan] ([yellow]{self.dim}d[/yellow])")
        summary.add_row("Files indexed", str(len(files)))
        summary.add_row("Total chunks", str(len(all_chunks)))
        summary.add_row("Cache hits", str(cached_count))
        summary.add_row("Newly embedded", str(len(new_chunks)))
        summary.add_row("Index output", f"[dim]{out_path.resolve()}[/dim]")
        summary.add_row("Time elapsed", f"{elapsed:.2f}s")

        console.print(
            Panel(
                summary,
                title="[bold green]✔ Index Built Successfully[/bold green]",
                title_align="left",
                border_style="green",
                box=box.ROUNDED,
                padding=(0, 2),
                expand=False,
            )
        )

        logger.info(
            "Index build completed: %d files, %d chunks (%d cached, %d embedded) in %.2fs.",
            len(files),
            len(all_chunks),
            cached_count,
            len(new_chunks),
            elapsed,
        )

        return IndexBuildResult(
            root_path=root,
            output_dir=out_path.resolve(),
            model_name=self.model_name,
            dim=self.dim,
            total_files=len(files),
            total_chunks=len(all_chunks),
            cached_chunks=cached_count,
            embedded_chunks=len(new_chunks),
            indexed_vectors=len(valid_indices),
            elapsed_sec=round(elapsed, 3),
        )
