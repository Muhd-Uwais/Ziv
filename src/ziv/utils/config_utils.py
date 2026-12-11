"""Global and project configuration management for Ziv."""

from __future__ import annotations

import json
import logging
import shutil

from typing import Any
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

from ziv.core.model_registry import (
    MODEL_FAST,
    MODEL_CODE,
    MODEL_ALIASES,
    MODEL_REGISTRY,
    REQUIRED_FILES,
)
from ziv.utils.errors import (
    ZivConfigError,
    ZivIndexNotFoundError,
    ZivModelNotFound
)
from ziv.utils.paths import GLOBAL_CONFIG_PATH, ZIV_HOME


logger = logging.getLogger(__name__)

try:
    VERSION = version("ziv")
except Exception:
    VERSION = "0.4.0"


REQUIRED_GLOBAL_FIELDS = {
    "config_schema_version",
    "default_model",
    "default_topk_search",
    "installed_models",
}

REQUIRED_PROJECT_FIELDS = {
    "index_schema_version",
    "indexed_with_model",
    "embedding_dim",
}

MIN_TOPK = 1
MAX_TOPK = 15


def _default_global_config() -> dict[str, Any]:
    """Return a fresh default global configuration dictionary."""
    return {
        "config_schema_version": 1,
        "ziv_version": VERSION,
        "default_model": None,
        "default_topk_search": 5,
        "installed_models": {},
    }


def _default_project_config() -> dict[str, Any]:
    """Return a fresh default project index configuration dictionary."""
    return {
        "index_schema_version": 1,
        "indexed_with_model": None,
        "embedding_dim": None,
        "chunk_count": 0,
        "file_count": 0,
        "indexed_at": None,
        "ziv_version": VERSION,
    }


def _pick_fallback_default(installed_models: dict[str, Any]) -> str | None:
    """Choose the best fallback default model from remaining installed models."""
    if not installed_models:
        return None
    if MODEL_CODE.model in installed_models:
        return MODEL_CODE.model
    if MODEL_FAST.model in installed_models:
        return MODEL_FAST.model
    return next(iter(installed_models))


def _backup_corrupt_file(path: Path) -> Path:
    """Move corrupt config to a timestamped .bak file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = path.with_suffix(f".bak_{timestamp}")
    shutil.move(str(path), str(backup_path))
    logger.warning("Corrupt config backed up to: %s", backup_path)
    return backup_path


def _write_config(path: Path, data: dict[str, Any]) -> None:
    """Atomically write JSON configuration to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")

    temp_path.write_text(
        json.dumps(data, indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(path)
    logger.debug("Wrote config to %s", path)


def _has_required_files(model_dir: Path) -> bool:
    """Check whether all required model files exist and are non-empty."""
    return all(
        (model_dir / rel_path).is_file()
        and (model_dir / rel_path).stat().st_size > 0
        for rel_path in REQUIRED_FILES
    )


def _model_scan() -> list[str]:
    """Scan ~/.ziv/models for valid, complete model directories."""
    models_dir = ZIV_HOME / "models"
    if not models_dir.exists():
        return []

    valid_dirs: list[str] = []
    for entry in models_dir.iterdir():
        if not entry.is_dir():
            continue
        if _has_required_files(entry):
            valid_dirs.append(entry.name)
        else:
            logger.debug(
                "Ignoring incomplete or invalid model directory on disk: %s",
                entry,
            )
    return valid_dirs


def _sync_installed_models(data: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """
    Two-way sync between ~/.ziv/models/ on disk and installed_models in config.json:
    1. Prune config entries whose folders are missing or incomplete on disk.
    2. Recover complete disk folders matching MODEL_REGISTRY that are missing from config.
    3. Ensure default_model points to a valid installed model (or None).
    """
    changed = False
    scanned_dirs = set(_model_scan())
    installed = data.setdefault("installed_models", {})

    # 1. Config -> Disk: prune entries missing or incomplete on disk
    stale_models = [
        model_name
        for model_name, meta in installed.items()
        if Path(meta["path"]).name not in scanned_dirs
    ]
    for model_name in stale_models:
        del installed[model_name]
        changed = True
        logger.warning(
            "Pruned missing or incomplete model '%s' from global config.",
            model_name,
        )

    # 2. Disk -> Config: recover valid un-registered model directories
    dir_to_spec = {
        spec.path.name: (model_key, spec)
        for model_key, spec in MODEL_REGISTRY.items()
    }
    for dir_name in scanned_dirs:
        if dir_name in dir_to_spec:
            model_key, spec = dir_to_spec[dir_name]
            if model_key not in installed:
                installed[model_key] = {
                    "model": spec.model,
                    "path": str(spec.path),
                    "embedding_dim": spec.embedding_dim,
                    "pooling": spec.pooling,
                    "max_length": spec.max_length,
                    "installed_at": None,
                    "recovered": True,
                }
                changed = True
                logger.info(
                    "Recovered model '%s' from disk scan into global config.",
                    model_key,
                )

    # 3. Ensure default_model is consistent with installed_models
    default_model = data.get("default_model")
    if default_model and default_model not in installed:
        new_default = _pick_fallback_default(installed)
        data["default_model"] = new_default
        changed = True
        logger.warning(
            "Active default model '%s' unavailable; reassigned to '%s'.",
            default_model,
            new_default,
        )
    elif not default_model and installed:
        new_default = _pick_fallback_default(installed)
        data["default_model"] = new_default
        changed = True
        logger.info("Assigned default_model to '%s'.", new_default)

    return data, changed


def read_global_config_raw() -> dict[str, Any] | None:
    """Read ~/.ziv/config.json as-is without validation or repair."""
    if not GLOBAL_CONFIG_PATH.exists():
        return None
    try:
        return json.loads(GLOBAL_CONFIG_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def read_project_config_raw(project_dir: Path) -> dict[str, Any] | None:
    """Read <project>/.ziv/index_config.json as-is without validation or repair."""
    config_path = project_dir / ".ziv" / "index_config.json"
    if not config_path.exists():
        return None
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def load_global_config(repair: bool = True) -> dict[str, Any]:
    """Load and optionally auto-repair ~/.ziv/config.json."""
    if not GLOBAL_CONFIG_PATH.exists():
        if not repair:
            raise ZivConfigError("Global config not found.")
        logger.info(
            "Global config not found; initializing defaults at %s", GLOBAL_CONFIG_PATH)
        data, _ = _sync_installed_models(_default_global_config())
        _write_config(GLOBAL_CONFIG_PATH, data)
        return data

    try:
        raw = GLOBAL_CONFIG_PATH.read_text(encoding="utf-8")
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        if not repair:
            raise ZivConfigError(
                f"Global config is not valid JSON: {exc}\nPath: {GLOBAL_CONFIG_PATH}"
            ) from exc

        backup = _backup_corrupt_file(GLOBAL_CONFIG_PATH)
        data, _ = _sync_installed_models(_default_global_config())
        _write_config(GLOBAL_CONFIG_PATH, data)
        logger.warning(
            "Global config had corrupt JSON. Reset to defaults (backup: %s).",
            backup,
        )
        return data

    if not isinstance(data, dict):
        if not repair:
            raise ZivConfigError(
                "Global config must be a JSON object, not a list or scalar."
            )
        backup = _backup_corrupt_file(GLOBAL_CONFIG_PATH)
        data, _ = _sync_installed_models(_default_global_config())
        _write_config(GLOBAL_CONFIG_PATH, data)
        logger.warning(
            "Global config had invalid root type. Reset to defaults (backup: %s).",
            backup,
        )
        return data

    dirty = False
    defaults = _default_global_config()
    missing = REQUIRED_GLOBAL_FIELDS - data.keys()
    if missing:
        if not repair:
            raise ZivConfigError(
                f"Global config missing required fields: {missing}")
        for field in missing:
            data[field] = defaults[field]
        dirty = True
        logger.info("Auto-filled missing global config fields: %s",
                    sorted(missing))

    data, synced = _sync_installed_models(data)
    if dirty or synced:
        _write_config(GLOBAL_CONFIG_PATH, data)

    return data


def load_project_config(project_dir: Path) -> dict[str, Any]:
    """Load <project>/.ziv/index_config.json."""
    config_path = project_dir / "index_config.json"

    if not config_path.exists():
        logger.debug(
            "Project config not found at %s; using defaults.", config_path)
        return _default_project_config()

    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ZivConfigError(
            f"Project index config is corrupt: {config_path}\n"
            "The index may be damaged. Run 'ziv build-index' to rebuild it."
        ) from exc

    if not isinstance(data, dict):
        raise ZivConfigError(
            f"Project index config has invalid format: {config_path}\n"
            "Run 'ziv build-index' to rebuild."
        )

    missing = REQUIRED_PROJECT_FIELDS - data.keys()
    if missing:
        raise ZivConfigError(
            f"Project index config is missing fields {missing}: {config_path}\n"
            "Run 'ziv build-index' to rebuild."
        )

    return data


def config_model_add(
    model: str,
    path: str | Path,
    dim: int,
    pooling: str,
    max_length: int,
    set_default: bool,
) -> None:
    """Register an installed model in ~/.ziv/config.json."""
    canonical = MODEL_ALIASES.get(model, model)
    data = load_global_config()

    data["installed_models"][canonical] = {
        "model": canonical,
        "path": str(path),
        "embedding_dim": dim,
        "pooling": pooling,
        "max_length": max_length,
        "installed_at": datetime.now(timezone.utc).isoformat(),
    }

    if not data.get("default_model") or set_default:
        data["default_model"] = canonical

    _write_config(GLOBAL_CONFIG_PATH, data)
    logger.info(
        "Registered model '%s' in global config (default_model=%s).",
        canonical,
        data["default_model"],
    )


def config_model_remove(model: str) -> str | None:
    """Remove a model from ~/.ziv/config.json and return the active default_model afterward."""
    canonical = MODEL_ALIASES.get(model, model)
    data = load_global_config()
    installed = data.setdefault("installed_models", {})

    if canonical not in installed:
        logger.warning(
            "Model '%s' was not registered in config.json; skipping config removal.",
            canonical,
        )
        return data.get("default_model")

    del installed[canonical]
    logger.info("Removed '%s' from installed_models in config.json.", canonical)

    if data.get("default_model") == canonical:
        new_default = _pick_fallback_default(installed)
        data["default_model"] = new_default
        if new_default:
            logger.warning(
                "Removed active default '%s'; reassigned default_model to '%s'.",
                canonical,
                new_default,
            )
        else:
            logger.warning(
                "Removed active default '%s'; no models remain (default_model=None).",
                canonical,
            )

    _write_config(GLOBAL_CONFIG_PATH, data)
    return data.get("default_model")


def set_default_model(model: str) -> str:
    """Switch the active default_model in ~/.ziv/config.json and return its canonical name."""
    canonical = MODEL_ALIASES.get(model, model)
    data = load_global_config()
    installed_models = data.get("installed_models", {})

    if canonical not in installed_models:
        logger.error(
            "Cannot set default model '%s': not installed.", canonical)
        raise ZivModelNotFound(f"Model '{canonical}' is not installed.")

    if data.get("default_model") == canonical:
        logger.info("Model '%s' is already set as default_model.", canonical)
        return canonical

    data["default_model"] = canonical
    _write_config(GLOBAL_CONFIG_PATH, data)
    logger.info("Default model updated to '%s'.", canonical)
    return canonical


def index_config(model: str, dim: int, chunk_count: int, file_count: int) -> None:
    """Write or update the project index_config.json after a successful build."""
    path = Path.cwd() / ".ziv"

    missing = [f for f in ("index.faiss", "id_map.json")
               if not (path / f).is_file()]
    if missing:
        raise ZivIndexNotFoundError(
            f"Cannot write index config — missing: {', '.join(missing)}"
        )

    config = load_project_config(path)
    config["indexed_with_model"] = model
    config["embedding_dim"] = dim
    config["chunk_count"] = chunk_count
    config["file_count"] = file_count
    config["indexed_at"] = datetime.now(timezone.utc).isoformat()

    _write_config(path / "index_config.json", config)
    logger.info(
        "Updated project index config for model '%s' (%d chunks).", model, chunk_count)


def resolve_server_model(model: str | None = None) -> dict[str, Any]:
    """
    Validate and return metadata for the requested model override,
    or fall back to default_model when model is None.
    """
    data = load_global_config()
    installed = data.get("installed_models", {})

    if model is not None:
        canonical = MODEL_ALIASES.get(model, model)
        if canonical not in MODEL_REGISTRY and canonical not in installed:
            available = ", ".join(MODEL_REGISTRY.keys())
            raise ZivModelNotFound(
                f"Unknown model '{model}'. Available models: {available}"
            )
        if canonical not in installed:
            raise ZivModelNotFound(
                f"Model '{canonical}' is not installed. "
                f"Run 'ziv model install {canonical}' first."
            )
    else:
        canonical = data.get("default_model")
        if not canonical or canonical not in installed:
            raise ZivModelNotFound(
                "No installed default model found. "
                "Run 'ziv model install <model>' first."
            )
    meta = installed[canonical]
    if not _has_required_files(Path(meta["path"])):
        raise ZivModelNotFound(
            f"Model '{canonical}' files are missing or incomplete on disk. "
            f"Run 'ziv model install {canonical} --force'."
        )

    return meta


def set_default_topk(topk: int) -> int:
    """Validate and persist default_topk_search (1–15) in ~/.ziv/config.json."""
    if isinstance(topk, bool) or not isinstance(topk, int) or not (MIN_TOPK <= topk <= MAX_TOPK):
        raise ZivConfigError(
            f"default_topk_search must be an integer between {MIN_TOPK} and {MAX_TOPK}, got {topk!r}."
        )

    data = load_global_config()
    if data.get("default_topk_search") == topk:
        logger.info("default_topk_search is already set to %d.", topk)
        return topk

    data["default_topk_search"] = topk
    _write_config(GLOBAL_CONFIG_PATH, data)
    logger.info("Updated default_topk_search to %d.", topk)
    return topk


def reset_global_config() -> dict[str, Any]:
    """Reset ~/.ziv/config.json to defaults and re-sync any valid models on disk."""
    data, _ = _sync_installed_models(_default_global_config())
    _write_config(GLOBAL_CONFIG_PATH, data)
    logger.info("Reset global config at %s to defaults.", GLOBAL_CONFIG_PATH)
    return data
