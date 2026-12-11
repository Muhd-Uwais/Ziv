from ziv.core.file_loader import load_files_from_directory


def test_loads_python_files(tmp_path):
    (tmp_path / "main.py").write_text("def hello_world(): pass", encoding="utf-8")
    files = load_files_from_directory(str(tmp_path))
    assert len(files) == 1
    assert "main.py" in files[0]["file_path"]


def test_skips_venv(tmp_path):
    venv = tmp_path / ".venv" / "lib"
    venv.mkdir(parents=True)
    (venv / "site.py").write_text("x = 1", encoding="utf-8")
    (tmp_path / "app.py").write_text("x = 1", encoding="utf-8")

    files = load_files_from_directory(str(tmp_path))
    assert len(files) == 1
    assert "app.py" in files[0]["file_path"]


def test_skips_pycache(tmp_path):
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "main.cpython-312.pyc").write_bytes(b"\x00\x01")
    (tmp_path / "app.py").write_text("x = 1", encoding="utf-8")

    files = load_files_from_directory(str(tmp_path))
    assert len(files) == 1
    assert "app.py" in files[0]["file_path"]


def test_empty_directory_returns_empty_list(tmp_path):
    assert load_files_from_directory(str(tmp_path)) == []
