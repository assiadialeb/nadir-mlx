"""Text mode is only offered for architectures the installed mlx-lm implements (MLX-142)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from django.test import override_settings

from orchestrator.model_utils import get_model_capabilities, prepare_model_for_text_inference
from orchestrator.server_manager import _validated_model_path
from orchestrator.ui_selectors import build_models_by_server_type

pytestmark = pytest.mark.ticket("MLX-142")

QWEN4_CONFIG = {
    "model_type": "qwen4_moe",
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "image_token_id": 248056,
    "text_config": {"model_type": "qwen4_moe_text"},
}


@pytest.fixture
def models_dir(tmp_path: Path):
    root = tmp_path / "models"
    root.mkdir()
    with override_settings(MODELS_DIR=str(root)):
        yield root


@pytest.fixture
def mlx_lm_types(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """Replace mlx-lm's resolver by one that knows only the returned (mutable) set."""
    known = {"glm4_moe"}

    def _get_classes(config: dict) -> tuple[None, None]:
        if config["model_type"] not in known:
            raise ValueError(f"Model type {config['model_type']} not supported.")
        return None, None

    package, utils = ModuleType("mlx_lm"), ModuleType("mlx_lm.utils")
    utils._get_classes = _get_classes
    package.utils = utils
    monkeypatch.setitem(sys.modules, "mlx_lm", package)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", utils)
    return known


def _write_model(models_dir: Path, name: str, config: dict) -> Path:
    folder = models_dir / name
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"w")
    return folder


def test_unknown_architecture_is_offered_as_multimodal_only(models_dir, mlx_lm_types) -> None:
    name = _write_model(models_dir, "Qwen4-35B-A3B-4bit-text", QWEN4_CONFIG).name
    caps = get_model_capabilities(name)
    assert caps["supports_text"] is False
    assert caps["supports_multimodal"] is True

    by_type = build_models_by_server_type([{"name": name, **caps}])
    assert name not in by_type["TEXT"]
    assert name in by_type["MULTIMODAL"]


def test_known_architecture_keeps_text(models_dir, mlx_lm_types) -> None:
    folder = _write_model(models_dir, "GLM-4.5-Air-5bit", {"model_type": "glm4_moe"})
    assert get_model_capabilities(folder.name)["supports_text"] is True
    assert _validated_model_path(folder.name, "TEXT") == str(folder.resolve())


def test_text_comes_back_once_mlx_lm_supports_the_architecture(models_dir, mlx_lm_types) -> None:
    folder = _write_model(models_dir, "Qwen4-35B-A3B-4bit-text", QWEN4_CONFIG)
    mlx_lm_types.add("qwen4_moe")
    assert get_model_capabilities(folder.name)["supports_text"] is True


def test_text_launch_is_rejected_and_points_to_multimodal(models_dir, mlx_lm_types) -> None:
    folder = _write_model(models_dir, "Qwen4-35B-A3B-4bit-text", QWEN4_CONFIG)
    with pytest.raises(ValueError, match="'qwen4_moe'.*Use Multimodal"):
        _validated_model_path(folder.name, "TEXT")
    assert _validated_model_path(folder.name, "MULTIMODAL") == str(folder.resolve())


def test_rejection_does_not_suggest_multimodal_when_unavailable(models_dir, mlx_lm_types) -> None:
    folder = _write_model(models_dir, "Mystery-7B", {"model_type": "mystery"})
    with pytest.raises(ValueError) as excinfo:
        prepare_model_for_text_inference(folder)
    assert "Multimodal" not in str(excinfo.value)


def test_missing_mlx_lm_does_not_hide_models(models_dir, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", None)
    folder = _write_model(models_dir, "Qwen4-35B-A3B-4bit-text", QWEN4_CONFIG)
    assert get_model_capabilities(folder.name)["supports_text"] is True
