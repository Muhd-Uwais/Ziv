import hashlib
import os
import numpy as np
import pytest
import requests

import ziv.api.process_manager as process_manager
import ziv.pipelines.index_builder as index_builder
import ziv.pipelines.retriever as retriever
from ziv.pipelines.index_builder import BuildIndex
from ziv.pipelines.retriever import Retriever

pytestmark = pytest.mark.usefixtures("indexed_repo")

CORPUS = {
    "auth.py": "def login(username, password):\n    # verify user credentials\n    pass",
    "database.py": "def connect_db(host, port):\n    # establish database connection\n    return connection",
    "utils.py": "def format_date(timestamp):\n    # convert unix timestamp to readable date\n    return str(timestamp)",
    "logger.py": "def log_error(message, level):\n    # write error to log file\n    pass",
    "parser.py": "def parse_config(filepath):\n    # read and parse yaml config file\n    return config",
}


def _fake_embed(texts: list[str], dim: int = 32) -> list[list[float]]:
    """Deterministic bag-of-words projection so lexical overlap ranks predictably offline."""
    vectors = []
    for text in texts:
        vec = np.zeros(dim, dtype=np.float32)
        for token in text.lower().replace("(", " ").replace(")", " ").split():
            idx = int(hashlib.sha256(token.encode()).hexdigest(), 16) % dim
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        vectors.append(vec.tolist())
    return vectors


@pytest.fixture
def indexed_repo(tmp_path, monkeypatch):
    for filename, content in CORPUS.items():
        (tmp_path / filename).write_text(content, encoding="utf-8")

    class FakeResp:
        def __init__(self, data, status_code=200):
            self._data = data
            self.status_code = status_code

        def json(self):
            return self._data

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    for mod in (process_manager, index_builder, retriever):
        monkeypatch.setattr(
            mod,
            "get_server_url",
            lambda: "http://127.0.0.1:44291",
            raising=False,
        )

    monkeypatch.setattr(
        requests,
        "get",
        lambda *a, **kw: FakeResp(
            {"model_status": "Ready", "model_name": "embedder-fast-onnx", "model_dim": 32}
        ),
    )

    def fake_post(url: str, json: dict | None = None, **kwargs):
        payload = json or {}
        if "chunks" in payload:
            return FakeResp(_fake_embed(payload["chunks"], dim=32))

        query_text = payload.get("query") or payload.get("text") or ""
        return FakeResp(_fake_embed([query_text], dim=32)[0])

    monkeypatch.setattr(requests, "post", fake_post)

    monkeypatch.chdir(tmp_path)
    BuildIndex().build_index(root_path=str(tmp_path))
    return tmp_path


def top_files(query: str, limit: int = 3) -> list[str]:
    results = Retriever().search(query, top_k=limit)
    return [os.path.basename(r["file_path"]) for r in results]


def test_auth_query():
    assert "auth.py" in top_files("login username password")


def test_database_query():
    assert "database.py" in top_files("connect database connection")


def test_config_query():
    assert "parser.py" in top_files("parse yaml config file")


def test_nonsense_query_does_not_crash():
    results = top_files("xkqzwpf random gibberish abc123")
    assert isinstance(results, list)