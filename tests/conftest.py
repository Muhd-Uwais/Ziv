from dataclasses import replace
from pathlib import Path
import pytest


@pytest.fixture
def isolated_ziv_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect Ziv's global config, models directory, and MODEL_REGISTRY paths into tmp_path."""
    ziv_home = tmp_path / ".ziv"
    models_dir = ziv_home / "models"
    config_path = ziv_home / "config.json"
    models_dir.mkdir(parents=True)

    monkeypatch.setenv("ZIV_HOME", str(ziv_home))
    for module_path in (
        "ziv.utils.paths",
        "ziv.utils.config_utils",
        "ziv.core.remover",
        "ziv.core.model_registry",
    ):
        monkeypatch.setattr(f"{module_path}.ZIV_HOME", ziv_home, raising=False)
        monkeypatch.setattr(f"{module_path}.MODELS_DIR",
                            models_dir, raising=False)
        monkeypatch.setattr(
            f"{module_path}.GLOBAL_CONFIG_PATH", config_path, raising=False)

    # Re-point pre-instantiated ModelSpec.path objects in MODEL_REGISTRY
    import ziv.core.model_registry as registry_mod
    import ziv.core.remover as remover_mod
    import ziv.utils.config_utils as config_mod

    patched_registry = {
        key: replace(spec, path=models_dir / spec.path.name)
        for key, spec in registry_mod.MODEL_REGISTRY.items()
    }
    for mod in (registry_mod, config_mod, remover_mod):
        monkeypatch.setattr(mod, "MODEL_REGISTRY",
                            patched_registry, raising=False)

    # Ensure _model_scan scans the temporary models_dir even if it captured MODELS_DIR at import time
    monkeypatch.setattr(
        config_mod,
        "_model_scan",
        lambda: [
            p.name
            for p in models_dir.iterdir()
            if p.is_dir() and (p / "model.onnx").is_file() and (p / "tokenizer.json").is_file()
        ],
        raising=False,
    )

    return ziv_home


def create_fake_model(models_dir: Path, folder_name: str, valid: bool = True) -> Path:
    """Helper to create a valid or incomplete model directory on disk."""
    model_dir = models_dir / folder_name
    model_dir.mkdir(parents=True, exist_ok=True)
    if valid:
        (model_dir / "model.onnx").write_bytes(b"fake-onnx-weights")
        (model_dir /
         "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
        (model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (model_dir /
         "config.json").write_text('{"hidden_size": 384}', encoding="utf-8")
    return model_dir
