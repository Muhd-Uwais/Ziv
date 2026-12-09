"""Recursive source-file discovery for the Ziv indexing pipeline."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TypedDict

__all__ = ["SourceFile", "load_files_from_directory"]

logger = logging.getLogger(__name__)


class SourceFile(TypedDict):
    """A discovered UTF-8 source file ready for chunking."""

    file_path: str
    content: str


_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".ziv",
        "build",
        "dist",
        ".eggs",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "htmlcov",
        ".tox",
        ".idea",
        ".vscode",
    }
)


def _is_venv_dir(path: Path) -> bool:
    """Return True if the directory looks like a Python virtual environment."""
    return (path / "pyvenv.cfg").is_file()


def _should_skip_dir(dir_path: Path) -> bool:
    """Return True if the directory should be pruned from traversal."""
    name = dir_path.name

    if name in _SKIP_DIR_NAMES:
        return True
    if name.endswith(".egg-info"):
        return True
    if _is_venv_dir(dir_path):
        return True
    if "site-packages" in dir_path.parts or "dist-packages" in dir_path.parts:
        return True

    return False


def load_files_from_directory(
    root_path: str | Path,
    extensions: set[str] | None = None,
) -> list[SourceFile]:
    """
    Walk a directory deterministically and return readable non-empty source files.

    Args:
        root_path: Root directory to scan.
        extensions: Allowed file extensions. Defaults to {".py"}.

    Returns:
        A sorted list of SourceFile records for downstream chunking.

    Raises:
        ValueError: If root_path does not exist or is not a directory.
    """
    root = Path(root_path)

    if not root.exists():
        logger.error("Directory scan failed: path does not exist: %s", root)
        raise ValueError(f"root_path does not exist: {root}")
    if not root.is_dir():
        logger.error(
            "Directory scan failed: path is not a directory: %s", root)
        raise ValueError(f"root_path is not a directory: {root}")

    if extensions is None:
        extensions = {".py"}

    normalized_extensions = {
        ext if ext.startswith(".") else f".{ext}"
        for ext in extensions
    }

    files_data: list[SourceFile] = []
    skipped_unreadable = 0
    skipped_empty = 0

    def _on_walk_error(err: OSError) -> None:
        logger.debug("OS error during directory walk: %s", err)

    for current_root, dirs, files in os.walk(root, followlinks=False, onerror=_on_walk_error):
        current_dir = Path(current_root)

        # Prune and sort in-place so os.walk traverses deterministically across OSes
        dirs[:] = sorted(
            directory_name
            for directory_name in dirs
            if not _should_skip_dir(current_dir / directory_name)
        )

        for filename in sorted(files):
            file_path = current_dir / filename

            if file_path.suffix not in normalized_extensions:
                continue

            try:
                if file_path.stat().st_size == 0:
                    skipped_empty += 1
                    continue
                content = file_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                logger.debug("Skipping unreadable file '%s': %s",
                             file_path, exc)
                skipped_unreadable += 1
                continue

            if not content.strip():
                skipped_empty += 1
                continue

            files_data.append(
                SourceFile(
                    file_path=str(file_path),
                    content=content,
                )
            )

    logger.info(
        "Discovered %d source file(s) under '%s' (skipped %d empty, %d unreadable).",
        len(files_data),
        root,
        skipped_empty,
        skipped_unreadable,
    )

    return files_data
