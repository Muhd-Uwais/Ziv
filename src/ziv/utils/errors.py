"""Central error definitions for Ziv."""

from __future__ import annotations


class ZivError(Exception):
    """Base exception for all Ziv domain errors."""


# ── Config errors ───────
class ZivConfigError(ZivError):
    """Config file is missing, malformed, or has invalid field values."""


# ── Server errors ───────
class ZivServerUnavailable(ZivError):
    """Server is not started or unreachable."""


class ZivServerAlreadyRunningError(ZivError):
    """Raised when attempting to start a server while one is already active."""

    def __init__(
        self,
        message: str,
        *,
        pid: int | None = None,
        url: str | None = None,
        model_name: str | None = None,
    ) -> None:
        super().__init__(message)
        self.pid = pid
        self.url = url
        self.model_name = model_name


class ZivPortInUseError(ZivError):
    """Raised when the requested TCP port is already bound."""


class ZivServerStartError(ZivError):
    """Raised when the background embedding server fails to start or become ready."""


class ZivServerStopError(ZivError):
    """Raised when the background embedding server cannot be terminated."""


# ── Model related errors ───────
class ZivDownloadError(ZivError, RuntimeError):
    """Raised when model download fails."""


class ZivModelVerificationError(ZivError, RuntimeError):
    """Raised when downloaded model files are invalid or incomplete."""


class ZivDiskSpaceError(ZivError, RuntimeError):
    """Raised when there is not enough disk space for the model."""


class ZivModelNotFound(ZivError, RuntimeError):
    """Raised when the requested model is unknown or not installed."""


class ZivDefaultModelError(ZivError, RuntimeError):
    """Raised when attempting to remove the active default model without --force."""


class ZivModelRemovalError(ZivError, RuntimeError):
    """Raised when model files cannot be safely deleted from disk."""


# ── Index errors ───────
class ZivIndexNotFoundError(ZivError):
    """Index file not found."""


class ZivIndexMismatchError(ZivError):
    """Raised when the active embedding model or dimension does not match the built index."""

    def __init__(
        self,
        message: str,
        *,
        indexed_model: str | None = None,
        indexed_dim: int | None = None,
        active_model: str | None = None,
        active_dim: int | None = None,
    ) -> None:
        super().__init__(message)
        self.indexed_model = indexed_model
        self.indexed_dim = indexed_dim
        self.active_model = active_model
        self.active_dim = active_dim


# ── Runtime errors ───────
class ZivRetryFailedError(ZivError, RuntimeError):
    """Raised when retry logic fails in downloader."""
