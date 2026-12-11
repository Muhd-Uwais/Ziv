"""Download and verify Ziv embedding models."""

from __future__ import annotations

import importlib.util
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypeVar

import huggingface_hub
from huggingface_hub import snapshot_download

from ziv.core.model_registry import (
    MODEL_ALIASES,
    MODEL_REGISTRY,
    REQUIRED_FILES,
    ModelSpec,
)
from ziv.utils.config_utils import (
    config_model_add,
    load_global_config,
)
from ziv.utils.errors import (
    ZivConfigError,
    ZivDiskSpaceError,
    ZivDownloadError,
    ZivModelNotFound,
    ZivModelVerificationError,
    ZivRetryFailedError,
)

logger = logging.getLogger(__name__)

# Enable hf_transfer only if the optional package is installed in the environment
if importlib.util.find_spec("hf_transfer") is not None:
    huggingface_hub.constants.HF_HUB_ENABLE_HF_TRANSFER = True
    logger.debug("hf_transfer detected; accelerated downloads enabled.")
else:
    logger.debug("hf_transfer not installed; using standard HTTP downloader.")

logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

T = TypeVar("T")
StageCallback = Callable[[str], None]


@dataclass(frozen=True)
class DownloadResult:
    """Summary returned after installing or verifying a model."""

    model: str
    repo_id: str
    path: Path
    embedding_dim: int
    pooling: str
    max_length: int
    size_mb: float
    already_installed: bool
    is_default: bool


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
                "Attempt %d/%d failed: %s. Retrying in %.1fs...",
                attempt + 1,
                max_retries,
                exc,
                sleep_time,
            )
            time.sleep(sleep_time)

    if last_exc is None:
        raise ZivRetryFailedError(
            "Retry operation failed without an exception.")

    raise last_exc


# ==== Model Resolution ====================

def resolve_model(model: str) -> ModelSpec:
    """Resolve a model alias or canonical name into its ModelSpec."""
    canonical = MODEL_ALIASES.get(model, model)
    logger.debug("Resolved model '%s' -> '%s'", model, canonical)

    try:
        return MODEL_REGISTRY[canonical]
    except KeyError as exc:
        logger.error("Unknown model identifier: '%s'", model)
        raise ZivModelNotFound(f"Unknown model: '{model}'.") from exc


# ==== Filesystem Validation ====================

def is_model_installed(model_path: Path) -> bool:
    """Check whether all required model files exist and are non-empty."""
    return all(
        (model_path / rel_path).is_file()
        and (model_path / rel_path).stat().st_size > 0
        for rel_path in REQUIRED_FILES
    )


# Backwards-compatible alias for any internal callers
_is_model_installed = is_model_installed


def has_installed_default_model() -> bool:
    """Return True if the configured default model exists on disk and is valid."""
    try:
        config = load_global_config(repair=False)
    except ZivConfigError:
        return False

    default_model = config.get("default_model")
    if not default_model:
        return False

    installed_models = config.get("installed_models", {})
    model_info = installed_models.get(default_model)
    if not model_info or not model_info.get("path"):
        return False

    return is_model_installed(Path(model_info["path"]))


def _dir_size_mb(path: Path) -> float:
    """Calculate total size of a directory in megabytes."""
    if not path.exists():
        return 0.0
    total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total_bytes / (1024 * 1024), 2)


def _check_disk_space(target_path: Path, required_mb: int, *, force: bool = False) -> None:
    """Ensure enough free disk space exists before downloading."""
    if not force and is_model_installed(target_path):
        logger.debug(
            "Skipping disk space check; '%s' is already installed.", target_path)
        return

    check_path = target_path
    while not check_path.exists() and check_path != check_path.parent:
        check_path = check_path.parent

    usage = shutil.disk_usage(check_path)
    free_mb = usage.free // (1024 * 1024)
    logger.debug(
        "Disk space check on %s: free=%dMB, required=~%dMB",
        check_path,
        free_mb,
        required_mb,
    )

    if free_mb < required_mb:
        logger.error(
            "Insufficient disk space at %s (required=~%dMB, available=%dMB).",
            check_path,
            required_mb,
            free_mb,
        )
        raise ZivDiskSpaceError(
            f"Insufficient disk space. Required: ~{required_mb}MB, Available: {free_mb}MB."
        )


# ==== Cleanup ====================

def _cleanup(path: Path) -> None:
    """Safely remove temporary or replaced directories inside ~/.ziv/models."""
    try:
        if not path.exists():
            return

        if not path.is_dir():
            logger.warning(
                "Expected directory during cleanup, skipping file: %s", path)
            return

        if "models" not in path.parts:
            logger.error(
                "Refusing unsafe cleanup outside models directory: %s", path)
            return

        logger.debug("Cleaning up directory: %s", path)
        shutil.rmtree(path)
    except Exception:
        logger.exception("Cleanup failed for path: %s", path)


# ==== Config Registration ====================

def _register_model(spec: ModelSpec, set_default: bool) -> None:
    """Register an installed model into ~/.ziv/config.json."""
    config_model_add(
        spec.model,
        str(spec.path),
        spec.embedding_dim,
        spec.pooling,
        spec.max_length,
        set_default=set_default,
    )


# ==== Download ====================

def _download_model_files(spec: ModelSpec, temp_path: Path) -> None:
    """Download model snapshot files into a temporary directory."""

    def operation() -> None:
        snapshot_download(
            repo_id=spec.repo_id,
            repo_type="model",
            local_dir=str(temp_path),
        )

    logger.info("Fetching snapshot '%s' into %s", spec.repo_id, temp_path)
    _retry(operation, max_retries=3, delay=2.0)


# ==== Install Pipeline ====================

def download_model(
    model: str,
    force: bool = False,
    set_default: bool = False,
    on_stage: StageCallback | None = None,
) -> DownloadResult:
    """Download, verify, and register a Ziv embedding model."""
    spec = resolve_model(model)
    model_path = spec.path
    temp_path = model_path.with_suffix(".tmp")

    logger.info(
        "Install requested for '%s' (repo=%s, force=%s, set_default=%s)",
        spec.model,
        spec.repo_id,
        force,
        set_default,
    )

    # ==== Existing install ==========
    if not force and is_model_installed(model_path):
        logger.info("Model '%s' is already installed at %s.",
                    spec.model, model_path)
        if on_stage:
            on_stage("Verifying existing registration...")
        try:
            _register_model(spec, set_default=set_default)
            config = load_global_config()
        except Exception as exc:
            logger.exception(
                "Failed to sync config for already-installed model '%s'", spec.model)
            raise ZivConfigError(
                f"Model files exist at '{model_path}', but updating config.json failed."
            ) from exc

        return DownloadResult(
            model=spec.model,
            repo_id=spec.repo_id,
            path=model_path.resolve(),
            embedding_dim=spec.embedding_dim,
            pooling=spec.pooling,
            max_length=spec.max_length,
            size_mb=_dir_size_mb(model_path),
            already_installed=True,
            is_default=config.get("default_model") == spec.model,
        )

    # ==== Pre-install validation ==========
    _check_disk_space(model_path, spec.estimated_size_mb, force=force)
    _cleanup(temp_path)

    # ==== Download ==========
    try:
        if on_stage:
            on_stage(f"Downloading {spec.repo_id}...")
        _download_model_files(spec, temp_path)
    except KeyboardInterrupt:
        logger.warning(
            "Download interrupted by user for '%s'; cleaning up.", spec.model)
        _cleanup(temp_path)
        raise
    except Exception as exc:
        _cleanup(temp_path)
        logger.exception("Download failed for model '%s'", spec.model)
        raise ZivDownloadError(
            f"Failed to download model '{spec.model}': {exc}") from exc

    # ==== Verification ==========
    if on_stage:
        on_stage("Verifying downloaded model files...")
    if not is_model_installed(temp_path):
        _cleanup(temp_path)
        logger.error(
            "Verification failed for '%s': missing or empty required files.", spec.model)
        raise ZivModelVerificationError(
            f"Downloaded files for '{spec.model}' are missing or corrupted."
        )

    # ==== Atomic install finalization ==========
    if on_stage:
        on_stage("Finalizing installation...")
    try:
        if model_path.exists():
            _cleanup(model_path)
        temp_path.rename(model_path)
        logger.info("Moved verified model files into %s", model_path)
    except Exception as exc:
        _cleanup(temp_path)
        logger.exception(
            "Failed to finalize installation for '%s'", spec.model)
        raise ZivDownloadError(
            f"Failed to finalize installation for '{spec.model}': {exc}"
        ) from exc

    # ==== Config registration ==========
    if on_stage:
        on_stage("Updating global config...")
    try:
        _retry(
            lambda: _register_model(spec, set_default),
            max_retries=3,
            delay=1.0,
        )
        config = load_global_config()
    except Exception as exc:
        logger.exception(
            "Config update failed after installing '%s'", spec.model)
        raise ZivConfigError(
            f"Model files were preserved at '{model_path.resolve()}', "
            "but updating ~/.ziv/config.json failed."
        ) from exc

    size_mb = _dir_size_mb(model_path)
    is_default = config.get("default_model") == spec.model
    logger.info(
        "Successfully installed '%s' (size=%.2f MB, is_default=%s)",
        spec.model,
        size_mb,
        is_default,
    )

    return DownloadResult(
        model=spec.model,
        repo_id=spec.repo_id,
        path=model_path.resolve(),
        embedding_dim=spec.embedding_dim,
        pooling=spec.pooling,
        max_length=spec.max_length,
        size_mb=size_mb,
        already_installed=False,
        is_default=is_default,
    )
