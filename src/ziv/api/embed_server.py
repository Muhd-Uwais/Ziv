"""FastAPI service for lightweight local text embedding."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from ziv.api.embedder import LightEmbedder
from ziv.utils.config_utils import resolve_server_model
from ziv.utils.errors import ZivConfigError, ZivModelNotFound

# Ensure background Uvicorn process emits structured timestamps to server.log
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

logger = logging.getLogger(__name__)

try:
    VERSION = version("ziv")
except Exception:
    VERSION = "0.4.0"


class ModelContainer:
    """Holds the shared embedding model instance and lifecycle state."""

    def __init__(self) -> None:
        self.model: LightEmbedder | None = None
        self.status: str = "initializing"
        self.model_name: str = ""
        self.model_dir: str = ""
        self.model_dim: int = 0
        self.load_duration_ms: float | None = None
        self.loaded_at: str | None = None

    def load(self) -> None:
        """Resolve and load the embedding model into memory once at startup."""
        start = time.monotonic()
        override_model = os.getenv("ZIV_SERVER_MODEL") or None
        logger.info("Resolving embedding model (override=%s)...", override_model or "none")

        model_meta = resolve_server_model(override_model)
        self.model_name = model_meta["model"]
        self.model_dir = model_meta["path"]
        self.model_dim = model_meta["embedding_dim"]

        logger.info("Loading model '%s' from %s...", self.model_name, self.model_dir)
        self.model = LightEmbedder(self.model_dir)
        self.status = "Ready"
        self.load_duration_ms = round((time.monotonic() - start) * 1000, 1)
        self.loaded_at = datetime.now(timezone.utc).isoformat()

        logger.info(
            "Model '%s' ready (dim=%d, load_time=%.1fms).",
            self.model_name,
            self.model_dim,
            self.load_duration_ms,
        )

    def unload(self) -> None:
        """Release model references during service shutdown."""
        logger.info("Unloading embedding model '%s'...", self.model_name or "none")
        self.model = None
        self.status = "stopped"

    def get_model(self) -> LightEmbedder:
        """Return the loaded model or raise HTTP 503 if unavailable."""
        if self.model is None or self.status != "Ready":
            logger.warning("Rejected inference request; model status is '%s'.", self.status)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model not ready: {self.status}",
            )
        return self.model


container = ModelContainer()


class QueryRequest(BaseModel):
    """Request body for single-query embedding."""

    query: str = Field(..., min_length=1, description="Query text to encode.")

    model_config = ConfigDict(extra="forbid")


class ChunksRequest(BaseModel):
    """Request body for batch text embedding."""

    chunks: list[str] = Field(
        ...,
        min_length=1,
        description="Non-empty list of text chunks to encode.",
    )

    model_config = ConfigDict(extra="forbid")


class HealthResponse(BaseModel):
    """Health-check response payload."""

    status: str
    model_status: str
    model_name: str
    model_dim: int
    load_duration_ms: float | None = None
    loaded_at: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load shared model resources on startup and release them on shutdown."""
    try:
        container.load()
        yield
    except (ZivModelNotFound, ZivConfigError) as exc:
        container.status = f"error: {exc}"
        logger.error("Embedding service configuration/model error: %s", exc)
        raise
    except Exception as exc:
        container.status = f"error: {exc}"
        logger.exception("Unexpected error starting embedding service")
        raise
    finally:
        container.unload()

app = FastAPI(
    title="Ziv Embedding Service",
    version=VERSION,
    lifespan=lifespan,
)


@app.post("/encode-chunks")
def encode_chunks(
    request: Annotated[
        ChunksRequest,
        Body(description="Batch of text chunks to encode."),
    ]
) -> list[list[float]]:
    """Encode a batch of text chunks into embedding vectors."""
    model = container.get_model()
    logger.debug("Encoding batch of %d chunk(s)...", len(request.chunks))
    try:
        embeddings = model.encode(request.chunks)
        return embeddings.tolist()
    except Exception as exc:
        logger.exception("Batch encoding failed for %d chunk(s)", len(request.chunks))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch encoding failed: {exc}",
        ) from exc


@app.post("/encode-query")
def encode_query(request: QueryRequest) -> list[float]:
    """Encode a single natural language query into an embedding vector."""
    model = container.get_model()
    logger.debug("Encoding query (len=%d)...", len(request.query))
    try:
        embeddings = model.encode(request.query)[0]
        return embeddings.tolist()
    except Exception as exc:
        logger.exception("Query encoding failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query encoding failed: {exc}",
        ) from exc


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service and model readiness metadata."""
    return HealthResponse(
        status="ok",
        model_status=container.status,
        model_name=container.model_name,
        model_dim=container.model_dim,
        load_duration_ms=container.load_duration_ms,
        loaded_at=container.loaded_at,
    )