"""Core model deletion and config cleanup logic."""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from ziv.core.model_registry import (
    MODEL_ALIASES,
    MODEL_REGISTRY,
    REQUIRED_FILES,
    ModelSpec,
)
from ziv.utils.config_utils import config_model_remove, load_global_config
from ziv.utils.errors import (
    ZivDefaultModelError,
    ZivModelNotFound,
    ZivModelRemovalError,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RemovalResult:
    """Summary returned after a successful model removal."""

    model: str
    freed_mb: float
    was_default: bool
    new_default: str | None


# ==== Model Resolution & Checks ====================

def _resolve_model(model: str) -> ModelSpec:
    """Resolve model aliases into canonical ModelSpec objects."""
    canonical = MODEL_ALIASES.get(model, model)
    logger.debug("Resolved model '%s' -> '%s'", model, canonical)

    try:
        return MODEL_REGISTRY[canonical]
    except KeyError as exc:
        logger.error("Unknown model identifier: '%s'", model)
        raise ZivModelNotFound(f"Unknown model: '{model}'.") from exc


def is_model_installed(model_path: Path) -> bool:
    """Check whether all required model files exist and are non-empty."""
    return all(
        (model_path / rel_path).is_file()
        and (model_path / rel_path).stat().st_size > 0
        for rel_path in REQUIRED_FILES
    )


def _dir_size_mb(path: Path) -> float:
    """Calculate total size of a directory in megabytes."""
    if not path.exists():
        return 0.0
    total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total_bytes / (1024 * 1024), 2)


# ==== Cleanup ====================

def _cleanup(path: Path) -> None:
    """Safely delete a model directory inside ~/.ziv/models."""
    if not path.exists():
        logger.debug("Model directory does not exist on disk; skipping rmtree: %s", path)
        return

    if not path.is_dir():
        raise ZivModelRemovalError(f"Expected directory at '{path}', but found a file.")

    if "models" not in path.parts:
        logger.error("Refusing unsafe cleanup outside models directory: %s", path)
        raise ZivModelRemovalError(f"Unsafe deletion path refused: {path}")

    try:
        logger.info("Deleting model directory: %s", path)
        shutil.rmtree(path)
    except OSError as exc:
        logger.exception("Filesystem deletion failed for %s", path)
        raise ZivModelRemovalError(f"Failed to delete '{path}': {exc}") from exc


# ==== Public API ====================

def remove_model(model: str, force: bool = False) -> RemovalResult:
    """Delete an installed model from disk and deregister it from config.json."""
    model_spec = _resolve_model(model)
    canonical = model_spec.model

    config = load_global_config()
    in_config = canonical in config.get("installed_models", {})
    on_disk = model_spec.path.exists()
    complete = is_model_installed(model_spec.path)

    logger.debug(
        "Model '%s' removal state: in_config=%s, on_disk=%s, complete=%s",
        canonical,
        in_config,
        on_disk,
        complete,
    )

    if not in_config and not on_disk:
        logger.error("Model '%s' is neither registered in config nor found on disk.", canonical)
        raise ZivModelNotFound(f"Model '{canonical}' is not installed.")

    if on_disk and not complete:
        logger.warning(
            "Model '%s' has incomplete files on disk; proceeding with cleanup.",
            canonical,
        )

    is_default = config.get("default_model") == canonical
    if is_default and not force:
        logger.warning(
            "Blocked removal of active default model '%s' without --force.",
            canonical,
        )
        raise ZivDefaultModelError(
            f"Model '{canonical}' is currently set as your active default model."
        )

    freed_mb = _dir_size_mb(model_spec.path)
    _cleanup(model_spec.path)

    if model_spec.path.exists():
        raise ZivModelRemovalError(
            f"Directory '{model_spec.path}' still exists after deletion."
        )

    new_default = config_model_remove(canonical)
    logger.info(
        "Removed model '%s' (freed %.2f MB, was_default=%s, new_default=%s).",
        canonical,
        freed_mb,
        is_default,
        new_default,
    )

    return RemovalResult(
        model=canonical,
        freed_mb=freed_mb,
        was_default=is_default,
        new_default=new_default,
    )