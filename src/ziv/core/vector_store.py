"""FAISS index lifecycle management for the Ziv search pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from ziv.utils.errors import ZivIndexMismatchError, ZivIndexNotFoundError

logger = logging.getLogger(__name__)

INDEX_FILENAME = "index.faiss"
ID_MAP_FILENAME = "id_map.json"
OUTPUT_DIR = ".ziv"


@dataclass(frozen=True)
class IndexBundle:
    """Loaded FAISS index paired with its chunk metadata and model provenance."""

    index: faiss.Index
    id_map: dict[int, dict[str, Any]]
    model: str
    dim: int


def _as_float32_matrix(embeddings: list[list[float]] | np.ndarray) -> np.ndarray:
    """Validate and return a contiguous 2D float32 matrix."""
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("embeddings must be a non-empty 2D matrix")
    return vectors


def build_and_save(
    embeddings: list[list[float]] | np.ndarray,
    metadata: list[dict[str, Any]],
    model: str,
    dim: int,
    output_dir: str | Path = OUTPUT_DIR,
) -> None:
    """Build a cosine-similarity FAISS IndexFlatIP index and atomically save it with metadata."""
    vectors = _as_float32_matrix(embeddings)

    if vectors.shape[1] != dim:
        raise ValueError(
            f"Embedding matrix width ({vectors.shape[1]}) does not match declared dim ({dim})."
        )

    if len(vectors) != len(metadata):
        raise ValueError(
            f"embeddings and metadata must have the same length "
            f"(got {len(vectors)} vs {len(metadata)})"
        )

    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    index_path = out / INDEX_FILENAME
    temp_index_path = out / f"{INDEX_FILENAME}.tmp"
    faiss.write_index(index, str(temp_index_path))
    temp_index_path.replace(index_path)

    id_map_payload = {
        "_meta": {
            "model": model,
            "dim": dim,
        },
        "chunks": {
            str(i): meta for i, meta in enumerate(metadata)
        },
    }

    id_map_path = out / ID_MAP_FILENAME
    temp_id_map_path = out / f"{ID_MAP_FILENAME}.tmp"
    temp_id_map_path.write_text(
        json.dumps(id_map_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temp_id_map_path.replace(id_map_path)

    logger.info(
        "FAISS index built: %d vectors, model='%s', dim=%d -> %s",
        len(vectors),
        model or "unknown",
        dim,
        out,
    )


def load_bundle(output_dir: str | Path = OUTPUT_DIR) -> IndexBundle:
    """Load the FAISS index, chunk metadata map, and recorded model/dimension metadata."""
    out = Path(output_dir)
    index_path = out / INDEX_FILENAME
    id_map_path = out / ID_MAP_FILENAME

    if not index_path.exists():
        raise ZivIndexNotFoundError(
            f"No FAISS index found at '{index_path}'. Run 'ziv build-index' first."
        )
    if not id_map_path.exists():
        raise ZivIndexNotFoundError(
            f"No ID map found at '{id_map_path}'. Run 'ziv build-index' first."
        )

    index = faiss.read_index(str(index_path))
    raw = json.loads(id_map_path.read_text(encoding="utf-8"))

    meta = raw.get("_meta", {})
    recorded_model = str(meta.get("model") or "")
    recorded_dim = int(meta.get("dim") or index.d)

    if recorded_dim != index.d:
        logger.warning(
            "Metadata dim (%d) differs from FAISS index.d (%d); using FAISS index.d.",
            recorded_dim,
            index.d,
        )
        recorded_dim = index.d

    raw_chunks = raw.get("chunks")
    if not isinstance(raw_chunks, dict):
        raise ValueError(f"Malformed chunks map in '{id_map_path}'.")

    id_map = {int(k): v for k, v in raw_chunks.items()}

    logger.info(
        "FAISS index loaded: %d vectors, model='%s', dim=%d from '%s'",
        index.ntotal,
        recorded_model or "unknown",
        recorded_dim,
        out,
    )
    return IndexBundle(
        index=index,
        id_map=id_map,
        model=recorded_model,
        dim=recorded_dim,
    )


def load(output_dir: str | Path = OUTPUT_DIR) -> tuple[faiss.Index, dict[int, dict[str, Any]]]:
    """Load the FAISS index and its metadata map from disk."""
    bundle = load_bundle(output_dir)
    return bundle.index, bundle.id_map


def search(
    index: faiss.Index,
    id_map: dict[int, dict[str, Any]],
    query_vector: np.ndarray | list[float],
    k: int = 5,
) -> list[dict[str, Any]]:
    """Return the top-k nearest chunks for a query vector."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    query = np.ascontiguousarray(query_vector, dtype=np.float32)
    if query.ndim == 1:
        query = query.reshape(1, -1)
    if query.ndim != 2 or query.shape[0] != 1:
        raise ValueError(
            "query_vector must be a 1D vector or a single-row matrix")

    if query.shape[1] != index.d:
        raise ZivIndexMismatchError(
            f"Query embedding dimension ({query.shape[1]}d) does not match "
            f"FAISS index dimension ({index.d}d). Rebuild the index with 'ziv build-index' "
            "or switch the server to the model used to build this index.",
            indexed_dim=index.d,
            active_dim=int(query.shape[1]),
        )

    faiss.normalize_L2(query)

    top_k = min(k, index.ntotal)
    if top_k == 0:
        return []

    scores, indices = index.search(query, top_k)

    results: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        chunk = id_map.get(int(idx))
        if chunk is None:
            logger.warning(
                "FAISS returned index %d with no metadata entry; skipping.", idx)
            continue

        results.append(
            {
                "score": float(score),
                "file_path": chunk["file_path"],
                "start_line": chunk["start_line"],
                "end_line": chunk["end_line"],
                "content": chunk["content"],
                "chunk_id": chunk["id"],
            }
        )

    return results


def is_index_built(output_dir: str | Path = OUTPUT_DIR) -> bool:
    """Return True if both persisted FAISS artefacts exist."""
    out = Path(output_dir)
    return (out / INDEX_FILENAME).exists() and (out / ID_MAP_FILENAME).exists()
