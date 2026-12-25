"""A chat model that has the type of a search model starts as a chat model (MLX-236)."""

from __future__ import annotations

import json

import pytest

from orchestrator import model_utils
from orchestrator.model_utils import EMBEDDING_MODEL_TYPES, VLM_MODEL_TYPES, get_model_capabilities
from orchestrator.server_manager import _validated_model_path
from orchestrator.ui_selectors import main_mode

pytestmark = pytest.mark.ticket("MLX-236")


@pytest.fixture()
def add(tmp_path, settings, monkeypatch):
    settings.MODELS_DIR = tmp_path
    for library in ("_mlx_embeddings_supports_config", "_mlx_vlm_supports_config"):
        monkeypatch.setattr(model_utils, library, lambda _config: True)
    monkeypatch.setattr(model_utils, "_mlx_lm_supports_config", lambda _config: False)

    def _add(name: str, model_type: str) -> str:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"model_type": model_type, "vision_config": {}}))
        (folder / "model.safetensors").write_bytes(b"w")
        return name

    return _add


@pytest.mark.ac("AC1")
@pytest.mark.parametrize("model_type", sorted(EMBEDDING_MODEL_TYPES & VLM_MODEL_TYPES))
def test_ac1_a_type_of_both_lists_is_a_chat_model(add, model_type):
    can = get_model_capabilities(add("Vision-4B-Instruct-4bit", model_type))
    assert main_mode(can) == "MULTIMODAL"


@pytest.mark.ac("AC2")
@pytest.mark.parametrize(("name", "kind"), [("Qwen3-VL-Embedding-2B", "EMBEDDING"), ("Qwen3-VL-Reranker-2B", "RERANKER")])
def test_ac2_the_name_says_that_it_is_a_search_model(add, name, kind):
    assert main_mode(get_model_capabilities(add(name, "qwen3_vl"))) == kind


@pytest.mark.ac("AC3")
def test_ac3_a_server_that_already_uses_the_other_kind_still_starts(add):
    name = add("Qwen3-VL-4B-Instruct-4bit", "qwen3_vl")
    assert _validated_model_path(name, "EMBEDDING").endswith(name)
