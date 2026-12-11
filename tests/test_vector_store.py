import json
import numpy as np
import pytest
import requests

import ziv.api.process_manager as process_manager
import ziv.pipelines.index_builder as index_builder
import ziv.pipelines.retriever as retriever
from ziv.pipelines.index_builder import BuildIndex
from ziv.pipelines.retriever import Retriever
from ziv.utils.errors import ZivIndexMismatchError


def _unit_vectors(rows: int, dim: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((rows, dim)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return mat


class _FakeResp:
    def __init__(self, data, status_code: int = 200):
        self._data = data
        self.status_code = status_code

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_search_raises_index_mismatch_when_server_model_changes(tmp_path, monkeypatch):
    # 1. Build an index using embedder-fast-onnx (dim=384)
    (tmp_path / "service.py").write_text(
        "def calculate_total(items):\n    return sum(items)\n",
        encoding="utf-8",
    )

    active_server_meta = {
        "model_status": "Ready",
        "model_name": "embedder-fast-onnx",
        "model_dim": 384,
    }

    for mod in (process_manager, index_builder, retriever):
        monkeypatch.setattr(mod, "get_server_url",
                            lambda: "http://127.0.0.1:44291", raising=False)

    monkeypatch.setattr(requests, "get", lambda *a, **
                        kw: _FakeResp(active_server_meta))
    monkeypatch.setattr(
        requests,
        "post",
        lambda url, json=None, **kw: _FakeResp(
            _unit_vectors(len(json["chunks"]), dim=384).tolist()
        ),
    )

    monkeypatch.chdir(tmp_path)
    BuildIndex().build_index(root_path=str(tmp_path))

    # 2. Switch the running server to embedder-code-onnx (dim=768) without re-indexing
    active_server_meta["model_name"] = "embedder-code-onnx"
    active_server_meta["model_dim"] = 768

    with pytest.raises(ZivIndexMismatchError) as exc_info:
        Retriever().search("calculate total", top_k=3)

    err = exc_info.value
    assert err.indexed_model == "embedder-fast-onnx"
    assert err.indexed_dim == 384
    assert err.active_model == "embedder-code-onnx"
    assert err.active_dim == 768


def test_incremental_rebuild_invalidates_cache_on_model_switch(tmp_path, monkeypatch):
    (tmp_path / "alpha.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (tmp_path / "beta.py").write_text("def beta():\n    return 2\n", encoding="utf-8")

    server_state = {
        "model_status": "Ready",
        "model_name": "embedder-fast-onnx",
        "model_dim": 384,
    }
    embedded_batches: list[int] = []

    for mod in (process_manager, index_builder, retriever):
        monkeypatch.setattr(mod, "get_server_url",
                            lambda: "http://127.0.0.1:44291", raising=False)

    monkeypatch.setattr(requests, "get", lambda *a, **
                        kw: _FakeResp(server_state))

    def fake_post(url: str, json: dict | None = None, **kwargs):
        chunks = (json or {}).get("chunks", [])
        embedded_batches.append(len(chunks))
        dim = server_state["model_dim"]
        return _FakeResp(_unit_vectors(len(chunks), dim=dim).tolist())

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.chdir(tmp_path)

    # Run 1: Cold build -> embeds 2 chunks
    BuildIndex().build_index(root_path=str(tmp_path))
    assert sum(embedded_batches) == 2

    # Run 2: Unchanged files -> 100% cache hit (0 chunks embedded)
    embedded_batches.clear()
    BuildIndex().build_index(root_path=str(tmp_path))
    assert sum(embedded_batches) == 0

    # Run 3: Model switched to 768d -> stale 384d cache invalidated, re-embeds all 2 chunks
    embedded_batches.clear()
    server_state["model_name"] = "embedder-code-onnx"
    server_state["model_dim"] = 768
    BuildIndex().build_index(root_path=str(tmp_path))
    assert sum(embedded_batches) == 2

    manifest = json.loads(
    (tmp_path / ".ziv" / "index_config.json").read_text(encoding="utf-8")
    )
    assert manifest["indexed_with_model"] == "embedder-code-onnx"
    assert manifest["embedding_dim"] == 768
