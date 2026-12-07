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


# ── Runtime errors ───────
class ZivRetryFailedError(ZivError, RuntimeError):
    """Raised when retry logic fails in downloader."""
