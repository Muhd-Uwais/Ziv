from typer.testing import CliRunner
from ziv.cli.main import app

runner = CliRunner()


def test_help_exits_zero():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0


def test_unknown_model_exits_nonzero():
    result = runner.invoke(app, ["start", "--model", "nonexistent_model"])
    assert result.exit_code != 0
    assert "Traceback" not in result.output


def test_search_without_index_shows_error_not_traceback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = runner.invoke(app, ["search", "test query"])
    assert results.exit_code != 0
    assert "Traceback" not in results.output


def test_version_flag():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "0.4" in result.output
