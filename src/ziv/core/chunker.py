"""Sliding-window line-based chunker for the Ziv indexing pipeline."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import TypedDict

from ziv.utils.hash_utils import compute_hash

__all__ = ["Chunk", "chunk_file", "chunk_directory"]

logger = logging.getLogger(__name__)


class Chunk(TypedDict):
    """
    A deterministic line-range chunk extracted from a source file.

    Fields:
        id:         Deterministic hash of file_path + start_line + end_line + content.
        file_path:  Source file path.
        start_line: 1-indexed start line (inclusive).
        end_line:   1-indexed end line (inclusive).
        content:    Newline-joined text of the chunk.
    """

    id: str
    file_path: str
    start_line: int
    end_line: int
    content: str


def _validate_chunk_params(chunk_size: int, overlap: int) -> None:
    """Validate chunk_size and overlap bounds."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError(
            f"chunk_size must be int, got {type(chunk_size).__name__!r}"
        )
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise TypeError(
            f"overlap must be int, got {type(overlap).__name__!r}"
        )
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if overlap < 0:
        raise ValueError(f"overlap must be >= 0, got {overlap}")
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be < chunk_size ({chunk_size})"
        )


def chunk_file(
    file_path: str,
    content: str,
    chunk_size: int = 40,
    overlap: int = 10,
) -> list[Chunk]:
    """
    Split file content into overlapping line-based chunks.

    Uses a sliding window of `chunk_size` lines with `overlap` shared lines.
    Each chunk receives a deterministic hash ID derived from path, range, and text.

    Args:
        file_path:  Source file path.
        content:    Full UTF-8 file text.
        chunk_size: Max lines per chunk (>= 1, default 40).
        overlap:    Overlap lines between adjacent chunks (0 <= overlap < chunk_size, default 10).

    Returns:
        List of `Chunk` records in file order, or `[]` if content is empty.

    Raises:
        TypeError: If chunk_size or overlap is not an int.
        ValueError: If chunk_size < 1 or overlap is out of bounds.
    """
    _validate_chunk_params(chunk_size, overlap)

    lines = content.splitlines()
    if not lines:
        logger.debug("Skipping empty content for '%s'.", file_path)
        return []

    total_lines = len(lines)

    if total_lines <= chunk_size:
        chunk_text = "\n".join(lines)
        chunk_id = compute_hash(f"{file_path}:1:{total_lines}:{chunk_text}")
        logger.debug("Chunked '%s' into 1 chunk (%d lines).",
                     file_path, total_lines)
        return [
            Chunk(
                id=chunk_id,
                file_path=file_path,
                start_line=1,
                end_line=total_lines,
                content=chunk_text,
            )
        ]

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    start = 0

    while start < total_lines:
        end = start + chunk_size
        chunk_lines = lines[start:end]
        if not chunk_lines:
            break

        chunk_text = "\n".join(chunk_lines)
        actual_end = min(end, total_lines)

        chunks.append(
            Chunk(
                id=compute_hash(
                    f"{file_path}:{start + 1}:{actual_end}:{chunk_text}"),
                file_path=file_path,
                start_line=start + 1,
                end_line=actual_end,
                content=chunk_text,
            )
        )
        start += step

    logger.debug(
        "Chunked '%s' into %d chunks (chunk_size=%d, overlap=%d).",
        file_path,
        len(chunks),
        chunk_size,
        overlap,
    )
    return chunks


def chunk_directory(
    files_data: Sequence[Mapping[str, str]],
    chunk_size: int = 40,
    overlap: int = 10,
) -> list[Chunk]:
    """
    Chunk all source file records in `files_data` and return a flat list of chunks.

    Args:
        files_data: Sequence of file records containing 'file_path' and 'content'.
        chunk_size: Forwarded to `chunk_file` (default 40).
        overlap:    Forwarded to `chunk_file` (default 10).

    Returns:
        Flat list of `Chunk` records ordered by file and line range.

    Raises:
        TypeError: If chunk_size or overlap is not an int.
        ValueError: If chunk_size/overlap is invalid or any record misses required keys.
    """
    _validate_chunk_params(chunk_size, overlap)

    all_chunks: list[Chunk] = []

    for idx, record in enumerate(files_data):
        missing = [k for k in ("file_path", "content") if k not in record]
        if missing:
            logger.error(
                "Invalid file record at index %d: missing keys %s", idx, missing)
            raise ValueError(f"files_data[{idx}] missing key(s): {missing}")

        file_chunks = chunk_file(
            record["file_path"],
            record["content"],
            chunk_size=chunk_size,
            overlap=overlap,
        )
        all_chunks.extend(file_chunks)

    logger.info(
        "Chunked %d file(s) into %d total chunk(s) (chunk_size=%d, overlap=%d).",
        len(files_data),
        len(all_chunks),
        chunk_size,
        overlap,
    )
    return all_chunks
