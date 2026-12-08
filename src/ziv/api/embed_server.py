"""FastAPI service for lightweight text embedding."""

import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException, status
from pydantic import BaseModel, Field, ConfigDict

from ziv.api.embedder import LightEmbedder
from ziv.utils.config_utils import resolve_server_model


logger = logging.getLogger(__name__)


class ModelContainer:
    """Holds the shared embedding model instance."""

    def __init__(self) -> None:
        self.model: LightEmbedder | None = None
        self.status: str = "initializing"
        self.model_name: str = ""
        self.model_dir: str = ""
        self.model_dim: int = 0

    def load(self) -> None:
        """Resolve and Load the embedding model into memory once at startup."""
        override_model = os.getenv("ZIV_SERVER_MODEL") or None
        model_meta = resolve_server_model(override_model)

        self.model_name = model_meta["model"]
        self.model_dir = model_meta["path"]
        self.model_dim = model_meta["embedding_dim"]

        logger.info("Loading model '%s' from %s", self.model_name, self.model_dir)
        self.model = LightEmbedder(self.model_dir)
        self.status = "Ready"
        logger.info("Model '%s' ready (dim=%d)", self.model_name, self.model_dim)

    def unload(self) -> None:
        """Release model reference during shutdown."""
        self.model = None
        self.status = "stopped"

    def get_model(self) -> LightEmbedder:
        """Return the loaded model or raise a 503 error."""
        if self.model is None or self.status != "Ready":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model not ready: {self.status}"
            )
        return self.model


container = ModelContainer()


class QueryRequest(BaseModel):
    """Request body for single-query embedding."""

    query: str = Field(..., min_length=1, description="Query text to encode.")


class ChunksRequest(BaseModel):
    """Request body for batch text embedding."""

    chunks: list[str] = Field(
        ...,
        min_length=1,
        description="Non-empty list of text chunks to encode."
    )

    model_config = ConfigDict(extra="forbid")


class HealthResponse(BaseModel):
    """Health-check response."""

    status: str
    model_status: str
    model_name: str
    model_dim: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load shared resources on startup and release them on shutdown."""
    try:
        container.load()
        yield
    except Exception as exc:
        container.status = f"error: {exc}"
        logger.exception("Failed to start embedding service")
        raise
    finally:
        container.unload()


app = FastAPI(
    title="Embedding Service",
    version="0.3.0",
    lifespan=lifespan,
)


@app.post("/encode-chunks")
def encode_chunks(
    request: Annotated[
        ChunksRequest,
        Body(description="Batch of text chunks to encode.")
    ]
) -> list[list[float]]:
    """Encode a batch of text chunks into embedding vectors."""
    model = container.get_model()
    embeddings = model.encode(request.chunks)
    return embeddings.tolist()


@app.post("/encode-query")
def encode_query(request: QueryRequest) -> list[float]:
    """Encode a single query into an embedding vector."""
    model = container.get_model()
    embeddings = model.encode(request.query)[0]
    return embeddings.tolist()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service and model health status."""
    return HealthResponse(
        status="ok",
        model_status=container.status,
        model_name=container.model_name,
        model_dim=container.model_dim,
    )
