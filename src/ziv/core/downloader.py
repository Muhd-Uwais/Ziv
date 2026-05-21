"""Download and verify the Ziv embedding model."""

from __future__ import annotations

import logging
import shutil
import time

from pathlib import Path
from typing import Callable, TypeVar

import huggingface_hub
from huggingface_hub import snapshot_download

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from ziv.core.model_registry import (
    REQUIRED_FILES,
    MODEL_REGISTRY,
    MODEL_ALIASES,
    ModelSpec,
)
from ziv.utils.config_utils import (
    init_model_add,
    load_global_config,
)
from ziv.utils.errors import (
    ZivDownloadError,
    ZivDiskSpaceError,
    ZivModelVerificationError,
    ZivRetryFailedError,
)


# ==== Setup ====================

console = Console()

logger = logging.getLogger(__name__)

huggingface_hub.constants.HF_HUB_ENABLE_HF_TRANSFER = True
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

T = TypeVar("T")


# ==== Retry ====================

def _retry(
    func: Callable[[], T],
    *,
    max_retries: int = 3,
    delay: float = 1.0,
    backoff_factor: float = 2.0,
) -> T:
    """Retry an operation with exponential backoff."""

    last_exc: Exception | None = None

    for attempt in range(max_retries):
        try:
            return func()

        except Exception as exc:
            last_exc = exc

            if attempt == max_retries - 1:
                break

            sleep_time = delay * (backoff_factor**attempt)

            logger.warning(
                "Retry %s/%s failed: %s. Sleeping %.1fs",
                attempt + 1,
                max_retries,
                exc,
                sleep_time,
            )

            time.sleep(sleep_time)

    if last_exc is None:
        raise ZivRetryFailedError(
            "Retry operation failed without exception."
        )

    raise last_exc


# ==== Model Resolution ====================

def _resolve_model(model: str) -> ModelSpec:
    """Resolve aliases into canonical model specs."""

    canonical = MODEL_ALIASES.get(model, model)

    try:
        return MODEL_REGISTRY[canonical]

    except KeyError as exc:
        raise ValueError(f"Unknown model: {model}") from exc


# ==== Filesystem Validation ====================

def has_installed_default_model() -> bool:
    """
    Return True if the configured default model
    exists and is valid.
    """

    config = load_global_config(repair=False)

    default_model = config.get("default_model")

    if not default_model:
        return False

    installed_models = config.get("installed_models", {})

    model_info = installed_models.get(default_model)

    if not model_info:
        return False

    model_path = Path(model_info["path"])

    return _is_model_installed(model_path)


def _is_model_installed(model_path: Path) -> bool:
    """Check whether all required model files exist."""

    return all(
        (model_path / rel_path).is_file()
        and (model_path / rel_path).stat().st_size > 0
        for rel_path in REQUIRED_FILES
    )


def _check_disk_space(target_path: Path, required_mb: int) -> None:
    """Ensure enough disk space exists before installation."""

    check_path = target_path

    while not check_path.exists():
        check_path = check_path.parent

    usage = shutil.disk_usage(check_path)

    free_mb = usage.free // (1024 * 1024)

    if free_mb < required_mb:
        raise ZivDiskSpaceError(
            f"Insufficient disk space. "
            f"Required: ~{required_mb}MB, "
            f"Available: {free_mb}MB"
        )


# ==== Cleanup ====================

def _cleanup(path: Path) -> None:
    """Safely remove temporary directories."""

    try:
        if not path.exists():
            return

        if not path.is_dir():
            return

        if "models" not in path.parts:
            logger.error(
                "Refusing unsafe cleanup outside models directory: %s",
                path,
            )
            return

        shutil.rmtree(path)

    except Exception:
        logger.exception("Cleanup failed: %s", path)


# ==== config Registration ====================

def _register_model(spec: ModelSpec) -> None:
    """Register installed model into global config."""

    init_model_add(
        spec.model,
        str(spec.path),
        spec.embedding_dim,
        spec.pooling,
        spec.max_length,
    )


# ==== UI ====================

def _show_already_installed(path: Path) -> None:
    """Display already-installed message."""

    console.print(
        Panel(
            Text.assemble(
                ("✔ Model already installed\n", "bold green"),
                (str(path.resolve()), "dim"),
            ),
            border_style="green",
            title="[bold green]ziv[/bold green]",
            expand=False,
        )
    )


def _show_install_banner(spec: ModelSpec) -> None:
    """Display install information."""

    console.print(
        Panel(
            Text.assemble(
                ("Downloading model: ", "bold white"),
                (spec.repo_id, "bold cyan"),
                ("\nDestination: ", "bold white"),
                (str(spec.path.resolve()), "dim"),
                (
                    f"\nEstimated Size: ~{spec.estimated_size_mb}MB",
                    "dim",
                ),
            ),
            border_style="cyan",
            title="[bold cyan]ziv · model install[/bold cyan]",
            expand=False,
        )
    )


def _show_config_failure(path: Path) -> None:
    """Display config recovery warning."""

    console.print(
        Panel(
            Text.assemble(
                (
                    "⚠ Model installed but config update failed\n\n",
                    "bold yellow",
                ),
                ("Model files were preserved at:\n", "white"),
                (str(path.resolve()), "dim"),
                ("\n\nTry running ", "white"),
                ("ziv init", "bold cyan"),
                (" again.", "white"),
            ),
            border_style="yellow",
            title="[bold yellow]ziv · notice[/bold yellow]",
            expand=False,
        )
    )


# ==== Download ====================

def _download_model_files(
    spec: ModelSpec,
    temp_path: Path,
) -> None:
    """Download model files into temporary directory."""

    def operation() -> None:
        snapshot_download(
            repo_id=spec.repo_id,
            repo_type="model",
            local_dir=str(temp_path),
        )

    with console.status(
        "[cyan]Downloading model files...[/cyan]",
        spinner="dots",
    ):
        _retry(
            operation,
            max_retries=3,
            delay=2.0,
        )


# ==== Install Pipeline ====================


def download_model(model: str) -> None:
    """Download and install a Ziv embedding model."""

    spec = _resolve_model(model)

    model_path = spec.path
    temp_path = model_path.with_suffix(".tmp")

    # ==== Existing install ==========

    if _is_model_installed(model_path):
        _show_already_installed(model_path)
        return

    # ==== Pre-install validation ==========

    _check_disk_space(
        model_path,
        spec.estimated_size_mb,
    )

    _cleanup(temp_path)

    _show_install_banner(spec)

    # ==== Download ==========

    try:
        _download_model_files(spec, temp_path)

    except KeyboardInterrupt:
        console.print(
            "\n[bold yellow]⚠ Download interrupted. Cleaning up...[/bold yellow]"
        )
        logger.warning(
            "Download interrupted by user: %s",
            spec.model,
        )

        _cleanup(temp_path)

        raise

    except Exception as exc:
        _cleanup(temp_path)

        logger.exception(
            "Download failed for model: %s",
            spec.model,
        )

        raise ZivDownloadError(
            f"Failed to download model: {spec.model}"
        ) from exc

    # ==== Verification ==========

    if not _is_model_installed(temp_path):
        _cleanup(temp_path)

        raise ZivModelVerificationError(
            "Required model files are missing or corrupted."
        )

    # ==== Atomic install finalization ==========

    try:
        if model_path.exists():
            _cleanup(model_path)

        temp_path.rename(model_path)

    except Exception as exc:
        _cleanup(temp_path)

        logger.exception(
            "Failed to finalize installation: %s",
            spec.model,
        )

        raise ZivDownloadError(
            "Failed to finalize model installation."
        ) from exc

    # ==== Config registration ==========

    try:
        with console.status(
            "[cyan]Updating global config...[/cyan]",
            spinner="dots",
        ):
            _retry(
                lambda: _register_model(spec),
                max_retries=3,
                delay=1.0,
            )

    except Exception:
        logger.exception(
            "Config update failed after install: %s",
            spec.model,
        )

        _show_config_failure(model_path)

        return

    # ==== Success =========

    console.print(
        Panel(
            Text.assemble(
                ("✔ Model installed successfully\n", "bold green"),
                (str(model_path.resolve()), "dim"),
            ),
            border_style="green",
            title="[bold green]ziv[/bold green]",
            expand=False,
        )
    )
