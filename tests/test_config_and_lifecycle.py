import json
import pytest

from tests.conftest import create_fake_model
from ziv.core.remover import remove_model
from ziv.utils.config_utils import (
    load_global_config,
    reset_global_config,
    set_default_topk,
)
from ziv.utils.errors import ZivConfigError, ZivDefaultModelError


# ── Config Corruption & Reset ────────────────────────────────────────────────


def test_corrupted_config_json_recovers_cleanly(isolated_ziv_home):
    config_file = isolated_ziv_home / "config.json"
    config_file.write_text(
        "{broken json without closing brace", encoding="utf-8")

    cfg = load_global_config(repair=True)

    assert cfg["default_topk_search"] == 5
    assert cfg["installed_models"] == {}
    # Original corrupted file should be backed up rather than silently lost
    backups = list(isolated_ziv_home.glob("config.bak_*"))
    assert len(backups) == 1


def test_reset_global_config_preserves_valid_models_on_disk(isolated_ziv_home):
    models_dir = isolated_ziv_home / "models"
    create_fake_model(models_dir, "embedder-fast-onnx", valid=True)
    set_default_topk(14)

    cfg = reset_global_config()

    assert cfg["default_topk_search"] == 5
    assert "embedder-fast-onnx" in cfg["installed_models"]

# ── Top-K Bounds Validation ──────────────────────────────────────────────────


@pytest.mark.parametrize("valid_k", [1, 5, 8, 15])
def test_set_default_topk_accepts_valid_range(isolated_ziv_home, valid_k):
    saved = set_default_topk(valid_k)
    assert saved == valid_k
    assert load_global_config()["default_topk_search"] == valid_k


@pytest.mark.parametrize("invalid_k", [0, -1, 16, 100, True, False, "5", 3.5])
def test_set_default_topk_rejects_out_of_bounds_and_booleans(isolated_ziv_home, invalid_k):
    with pytest.raises(ZivConfigError):
        set_default_topk(invalid_k)  # type: ignore[arg-type]


# ── Model Lifecycle & Disk-to-Config Sync ────────────────────────────────────


def test_sync_prunes_incomplete_model_directory(isolated_ziv_home):
    models_dir = isolated_ziv_home / "models"
    create_fake_model(models_dir, "embedder-fast-onnx", valid=True)
    # Simulate an interrupted download missing model.onnx and tokenizer.json
    create_fake_model(models_dir, "embedder-code-onnx", valid=False)

    cfg = load_global_config(repair=True)

    assert "embedder-fast-onnx" in cfg["installed_models"]
    assert "embedder-code-onnx" not in cfg["installed_models"]


def test_remove_model_blocks_active_default_without_force(isolated_ziv_home):
    models_dir = isolated_ziv_home / "models"
    create_fake_model(models_dir, "embedder-fast-onnx", valid=True)
    cfg = load_global_config(repair=True)
    assert cfg["default_model"] == "embedder-fast-onnx"

    with pytest.raises(ZivDefaultModelError):
        remove_model("fast", force=False)

    assert (models_dir / "embedder-fast-onnx").exists()


def test_remove_model_with_force_deletes_and_reassigns_default(isolated_ziv_home):
    models_dir = isolated_ziv_home / "models"
    create_fake_model(models_dir, "embedder-fast-onnx", valid=True)
    cfg = load_global_config(repair=True)
    assert cfg["default_model"] == "embedder-fast-onnx"

    # Add a second model on disk so a fallback candidate exists
    create_fake_model(models_dir, "embedder-code-onnx", valid=True)

    remove_model("fast", force=True)

    assert not (models_dir / "embedder-fast-onnx").exists()
    updated_cfg = load_global_config()
    assert updated_cfg["default_model"] == "embedder-code-onnx"
