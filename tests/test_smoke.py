import pytest
from typer.testing import CliRunner

from ziv.cli.main import app
from ziv.utils.config_utils import load_global_config

runner = CliRunner(env={"COLUMNS": "240"})


def _has_both_models_installed() -> bool:
    try:
        installed = load_global_config().get("installed_models", {})
        return "embedder-fast-onnx" in installed and "embedder-code-onnx" in installed
    except Exception:
        return False


@pytest.mark.smoke
@pytest.mark.skipif(
    not _has_both_models_installed(),
    reason="Live smoke test requires both embedder-fast-onnx and embedder-code-onnx installed.",
)
def test_full_end_to_end_live_workflow(tmp_path, monkeypatch):
    # Create a small realistic project in tmp_path
    (tmp_path / "auth.py").write_text(
        "def verify_jwt_token(token: str) -> dict:\n"
        "    '''Decode and validate user bearer token signature.'''\n"
        "    return {'sub': 'user_123'}\n",
        encoding="utf-8",
    )
    (tmp_path / "db.py").write_text(
        "def open_postgres_pool(dsn: str, max_connections: int = 10):\n"
        "    '''Initialize SQL connection pool.'''\n"
        "    return None\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)

    # Ensure clean starting state
    runner.invoke(app, ["stop"])

    try:
        # 1. Start server with fast (384d) model & build index
        res = runner.invoke(app, ["start", "--model", "fast"])
        assert res.exit_code == 0, res.output

        res = runner.invoke(app, ["status"])
        assert res.exit_code == 0, res.output
        assert "embedder-fast-onnx" in res.output

        res = runner.invoke(app, ["build-index", "."])
        assert res.exit_code == 0, res.output

        # 2. Search should rank auth.py at the top
        res = runner.invoke(app, ["search", "decode jwt bearer token"])
        assert res.exit_code == 0, res.output
        assert "auth.py" in res.output

        # 3. Switch server to code (768d) model without rebuilding index -> must catch mismatch cleanly
        res = runner.invoke(app, ["stop"])
        assert res.exit_code == 0, res.output

        res = runner.invoke(app, ["start", "--model", "code"])
        assert res.exit_code == 0, res.output

        res = runner.invoke(app, ["search", "decode jwt bearer token"])
        assert res.exit_code != 0
        assert "Traceback" not in res.output
        assert "mismatch" in res.output.lower()

        # 4. Rebuild index with 768d model and verify search succeeds
        res = runner.invoke(app, ["build-index", "."])
        assert res.exit_code == 0, res.output

        res = runner.invoke(app, ["search", "postgres database connection pool"])
        assert res.exit_code == 0, res.output
        assert "db.py" in res.output
    finally:
        # Always tear down background server even if an assertion fails
        runner.invoke(app, ["stop"])