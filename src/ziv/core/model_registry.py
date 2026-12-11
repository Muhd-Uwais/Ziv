from dataclasses import dataclass
from pathlib import Path

from ziv.utils.paths import ZIV_HOME


@dataclass(frozen=True)
class ModelSpec:
    model: str
    repo_id: str
    path: Path
    embedding_dim: int
    pooling: str
    max_length: int
    estimated_size_mb: int = 0


REQUIRED_FILES = [
    "model.onnx",
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "1_Pooling/config.json",
]


MODEL_FAST = ModelSpec(
    model="embedder-fast-onnx",
    repo_id="ziv-ai/embedder-fast-onnx",
    path=ZIV_HOME / "models" / "embedder-fast-onnx",
    embedding_dim=384,
    pooling="mean",
    max_length=256,
    estimated_size_mb=100,
)

MODEL_CODE = ModelSpec(
    model="embedder-code-onnx",
    repo_id="ziv-ai/embedder-code-onnx",
    path=ZIV_HOME / "models" / "embedder-code-onnx",
    embedding_dim=768,
    pooling="cls",
    max_length=8192,
    estimated_size_mb=200,
)


MODEL_REGISTRY = {
    MODEL_FAST.model: MODEL_FAST,
    MODEL_CODE.model: MODEL_CODE,
}

MODEL_ALIASES = {
    "fast": MODEL_FAST.model,
    "code": MODEL_CODE.model,
}
