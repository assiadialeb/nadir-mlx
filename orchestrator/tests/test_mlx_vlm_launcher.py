import json
import os
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock

import pytest
from django.test import override_settings

from orchestrator.mlx_vlm_launcher import _install_model_alias_patch, _set_reasoning_marks
from orchestrator.model_utils import requires_relaxed_weight_loading


def _write_gemma4_config(model_dir: Path, *, num_kv_shared_layers: int) -> None:
    config = {
        "model_type": "gemma4",
        "text_config": {"num_kv_shared_layers": num_kv_shared_layers},
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")


def test_model_requires_relaxed_weight_loading_for_mlx_gemma4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with override_settings(MODELS_DIR=str(tmp_path)):
        model_dir = tmp_path / "gemma-4-e2b-it-4bit"
        model_dir.mkdir()
        _write_gemma4_config(model_dir, num_kv_shared_layers=20)
        (model_dir / "model.safetensors").write_bytes(b"placeholder")

        class FakeHandle:
            def metadata(self) -> dict[str, str]:
                return {"format": "mlx"}

            def __enter__(self) -> "FakeHandle":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        def fake_safe_open(path: str, framework: str) -> FakeHandle:
            return FakeHandle()

        monkeypatch.setattr("safetensors.safe_open", fake_safe_open)

        assert requires_relaxed_weight_loading(model_dir) is True


def test_model_requires_relaxed_weight_loading_false_without_kv_shared(tmp_path: Path) -> None:
    with override_settings(MODELS_DIR=str(tmp_path)):
        model_dir = tmp_path / "other-model"
        model_dir.mkdir()
        config = {"model_type": "gemma4", "text_config": {"num_kv_shared_layers": 0}}
        (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

        assert requires_relaxed_weight_loading(model_dir) is False


def test_alias_patch_forwards_get_cached_model_kwargs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    model_dir = tmp_path / "qwen4-demo"
    model_dir.mkdir()
    original = MagicMock(return_value="loaded")
    fake_app = MagicMock()
    fake_app.get_cached_model = original
    fake_app._INHERIT_ADAPTER = object()
    fake_server = MagicMock()
    fake_openai = MagicMock(get_cached_model=None)
    fake_anthropic = MagicMock(get_cached_model=None)

    def fake_import(name: str):
        if name == "mlx_vlm.server.app":
            return fake_app
        if name == "mlx_vlm.server":
            return fake_server
        if name == "mlx_vlm.server.openai":
            return fake_openai
        if name == "mlx_vlm.server.anthropic":
            return fake_anthropic
        return importlib.__import__(name)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    _install_model_alias_patch(model_dir, api_model_id="Qwen4-Alias")
    cancel = Event()
    fake_app.get_cached_model("Qwen4-Alias", cancel_event=cancel, revision="main")
    original.assert_called_once()
    _args, kwargs = original.call_args
    assert _args[0] == str(model_dir.resolve())
    assert kwargs["cancel_event"] is cancel
    assert kwargs["revision"] == "main"


def test_model_requires_relaxed_weight_loading_false_for_non_gemma4(tmp_path: Path) -> None:
    with override_settings(MODELS_DIR=str(tmp_path)):
        model_dir = tmp_path / "qwen-model"
        model_dir.mkdir()
        config = {"model_type": "qwen2_vl", "text_config": {"num_kv_shared_layers": 20}}
        (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

        assert requires_relaxed_weight_loading(model_dir) is False


@pytest.mark.ticket("MLX-312")
@pytest.mark.ac("MLX-312:AC1", "MLX-312:AC4")
@pytest.mark.parametrize(("model_type", "marks"), [
    ("gemma4", ("<|channel>", "<channel|>")),
    ("gemma4_unified", ("<|channel>", "<channel|>")),
    ("qwen3_5_moe", (None, None)),
    (None, (None, None)),
])
def test_the_reasoning_of_gemma4_can_be_limited(monkeypatch, model_type, marks) -> None:
    names = ("MLX_VLM_THINKING_START_TOKEN", "MLX_VLM_THINKING_END_TOKEN")
    for name in names:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    _set_reasoning_marks(model_type)
    assert tuple(map(os.environ.get, names)) == marks
