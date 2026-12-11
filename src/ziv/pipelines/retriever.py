"""Retriever pipeline for semantic search over a built Ziv index."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import requests

from ziv.api.process_manager import get_server_url
from ziv.core.vector_store import is_index_built, load_bundle, search as search_index
from ziv.utils.cli_utils import console
from ziv.utils.config_utils import read_project_config_raw
from ziv.utils.errors import (
    ZivError,
    ZivIndexMismatchError,
    ZivIndexNotFoundError,
    ZivServerUnavailable,
)

logger = logging.getLogger(__name__)

HEALTH_TIMEOUT = (3.0, 5.0)
ENCODE_TIMEOUT = (5.0, 30.0)


class Retriever:
    """Load the persisted FAISS index and run compatibility-checked semantic search."""

    def __init__(self, index_path: str | Path = ".ziv") -> None:
        self.index_path = Path(index_path)
        self.api_link = get_server_url()

        if not is_index_built(self.index_path):
            logger.error(
                "Search aborted: no FAISS index found in '%s'.", self.index_path)
            raise ZivIndexNotFoundError(
                f"No FAISS index found in '{self.index_path}'. Run 'ziv build-index' first."
            )

        bundle = load_bundle(self.index_path)
        self.index = bundle.index
        self.id_map = bundle.id_map
        self.indexed_dim: int = bundle.dim
        self.indexed_model: str = bundle.model

        # Fallback for indexes built before _meta.model was recorded in id_map.json
        if not self.indexed_model:
            project_cfg = read_project_config_raw(self.index_path.parent) or {}
            self.indexed_model = str(
                project_cfg.get("indexed_with_model") or "")

    def _verify_server_compatibility(self) -> None:
        """
        Verify the embedding server is reachable, ready, and matches the model
        and vector dimension used to build the local FAISS index.
        """
        if self.api_link is None:
            self.api_link = get_server_url()

        if self.api_link is None:
            logger.error("Search failed: embedding server is not running.")
            raise ZivServerUnavailable("Embedding server is not running.")

        health_url = f"{self.api_link.rstrip('/')}/health"
        try:
            response = requests.get(health_url, timeout=HEALTH_TIMEOUT)
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            logger.error(
                "Search failed: embedding server unreachable at %s: %s", health_url, exc)
            raise ZivServerUnavailable(
                f"Embedding server is unreachable at {self.api_link}."
            ) from exc

        model_status = payload.get("model_status")
        if model_status != "Ready":
            raise ZivServerUnavailable(
                f"Embedding server model is not ready (status: {model_status})."
            )

        active_model = str(payload.get("model_name") or "")
        active_dim = payload.get("model_dim")

        dim_mismatch = isinstance(
            active_dim, int) and active_dim != self.indexed_dim
        model_mismatch = (
            bool(self.indexed_model)
            and bool(active_model)
            and active_model != self.indexed_model
        )

        if dim_mismatch or model_mismatch:
            indexed_desc = (
                f"'{self.indexed_model}' ({self.indexed_dim}d)"
                if self.indexed_model
                else f"{self.indexed_dim}d"
            )
            active_desc = (
                f"'{active_model}' ({active_dim}d)"
                if active_model and active_dim
                else active_model or f"{active_dim}d"
            )

            switch_cmd = (
                f"ziv stop && ziv start -m {self.indexed_model}"
                if self.indexed_model
                else "ziv stop && ziv start -m <indexed-model>"
            )

            message = (
                f"Index/model mismatch: this index was built with {indexed_desc}, "
                f"but the running server uses {active_desc}.\n"
                f"• Switch server back: {switch_cmd}\n"
                f"• Or rebuild index with active model: ziv build-index"
            )
            logger.warning(
                "Blocked search due to model/dimension mismatch (index=%s, server=%s).",
                indexed_desc,
                active_desc,
            )
            raise ZivIndexMismatchError(
                message,
                indexed_model=self.indexed_model or None,
                indexed_dim=self.indexed_dim,
                active_model=active_model or None,
                active_dim=active_dim if isinstance(active_dim, int) else None,
            )

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Encode a natural-language query and return the top-k most relevant code chunks.

        Raises:
            ZivServerUnavailable: If the background embedding server is offline.
            ZivIndexMismatchError: If the active model/dimension differs from the index.
            ZivError: If query encoding or similarity search fails.
        """
        self._verify_server_compatibility()
        assert self.api_link is not None

        encode_url = f"{self.api_link.rstrip('/')}/encode-query"

        with console.status("[bold cyan]Analyzing query...[/bold cyan]", spinner="point"):
            try:
                response = requests.post(
                    encode_url,
                    json={"query": query},
                    timeout=ENCODE_TIMEOUT,
                )
                response.raise_for_status()
                query_vector = np.asarray(response.json(), dtype=np.float32)
                logger.debug("Encoded query %r -> vector shape %s",
                             query, query_vector.shape)
            except requests.ConnectionError as exc:
                logger.error(
                    "Lost connection to embedding server during search: %s", exc)
                raise ZivServerUnavailable(
                    "Lost connection to the embedding server."
                ) from exc
            except requests.RequestException as exc:
                logger.exception("Query encoding request failed")
                raise ZivError(f"Failed to encode query: {exc}") from exc
            except ValueError as exc:
                logger.exception("Invalid query embedding JSON response")
                raise ZivError(
                    f"Invalid embedding response from server: {exc}") from exc

        if query_vector.ndim != 1 or query_vector.shape[0] != self.indexed_dim:
            raise ZivIndexMismatchError(
                f"Query vector dimension ({query_vector.shape}) does not match "
                f"index dimension ({self.indexed_dim}d). Run 'ziv build-index' to rebuild.",
                indexed_model=self.indexed_model or None,
                indexed_dim=self.indexed_dim,
                active_dim=int(
                    query_vector.shape[-1]) if query_vector.ndim >= 1 else None,
            )

        results = search_index(
            self.index,
            self.id_map,
            query_vector,
            k=top_k,
        )
        logger.info("Returned %d matching chunk(s) for query %r.",
                    len(results), query)
        return results
