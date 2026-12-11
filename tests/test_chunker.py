import pytest
from ziv.core.chunker import chunk_file


def test_empty_file_returns_no_chunks():
    assert chunk_file("empty.py", "") == []


def test_short_file_produces_single_exact_span_chunk():
    content = "\n".join(f"line_{i} = {i}" for i in range(1, 11))  # 10 lines
    chunks = chunk_file("short.py", content, chunk_size=40, overlap=10)

    assert len(chunks) == 1
    assert chunks[0]["start_line"] == 1
    assert chunks[0]["end_line"] == 10
    assert chunks[0]["file_path"] == "short.py"


def test_sliding_window_line_spans_and_overlap():
    # 100 lines with chunk_size=40, overlap=10 -> stride = 30
    content = "\n".join(f"x_{i} = {i}" for i in range(1, 101))
    chunks = chunk_file("long.py", content, chunk_size=40, overlap=10)

    spans = [(c["start_line"], c["end_line"]) for c in chunks]
    assert spans == [(1, 40), (31, 70), (61, 100), (91, 100)]


@pytest.mark.parametrize(
    "chunk_size,overlap",
    [
        (40, 40),   # zero stride -> infinite loop risk
        (40, 50),   # negative stride
        (0, 0),     # non-positive chunk_size
        (-10, 2),   # negative chunk_size
        (40, -1),   # negative overlap
    ],
)
def test_invalid_window_parameters_raise_value_error(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_file("bad.py", "a = 1\nb = 2\n",
                   chunk_size=chunk_size, overlap=overlap)


def test_chunk_ids_are_deterministic_and_sensitive_to_changes():
    code_v1 = "def add(a, b):\n    return a + b\n"
    code_v2 = "def add(a, b):\n    return a - b\n"

    c1_first = chunk_file("math_ops.py", code_v1)
    c1_second = chunk_file("math_ops.py", code_v1)
    c2 = chunk_file("math_ops.py", code_v2)
    c1_moved = chunk_file("other_pkg/math_ops.py", code_v1)

    # Identical file + content -> identical ID (required for incremental cache hits)
    assert c1_first[0]["id"] == c1_second[0]["id"]
    # Content edit -> new ID
    assert c1_first[0]["id"] != c2[0]["id"]
    # File rename/move -> new ID
    assert c1_first[0]["id"] != c1_moved[0]["id"]
