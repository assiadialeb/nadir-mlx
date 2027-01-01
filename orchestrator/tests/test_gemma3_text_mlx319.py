"""The Gemma 3 models published without their image part (MLX-319)."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from orchestrator import engine_gemma3, model_rows, model_utils
from orchestrator.model_utils import model_reads_images, supports_multimodal_mode
from orchestrator.models import InferenceInstance
from orchestrator.playground import playground_models

pytestmark = [pytest.mark.django_db, pytest.mark.ticket("MLX-319"), pytest.mark.ac("MLX-319:AC8")]

STRETCH = {"factor": 8.0, "rope_type": "linear"}
# As mlx-community publishes TranslateGemma.
CONFIG = {
    "model_type": "gemma3", "architectures": ["Gemma3ForConditionalGeneration"], "image_token_index": 262144,
    "mm_tokens_per_image": 256, "quantization": {"bits": 4, "group_size": 64},
    "text_config": {
        "model_type": "gemma3_text", "hidden_size": 2560, "rope_scaling": None,
        "rope_parameters": {"full_attention": STRETCH, "sliding_attention": {"rope_type": "default"}},
    },
}
LANGUAGES = '{# source_lang_code target_lang_code #}{% set languages = {"en": "English", "fr": "French"} %}'


@pytest.fixture
def folder(settings, tmp_path, monkeypatch):
    settings.MODELS_DIR = str(tmp_path)
    monkeypatch.setattr(model_utils, "_mlx_lm_supports_config", lambda _config: True)
    monkeypatch.setattr(model_utils, "_mlx_vlm_supports_config", lambda _config: True)
    path = tmp_path / "gemma"
    path.mkdir()
    (path / "config.json").write_text(json.dumps(CONFIG))
    (path / "model.safetensors").write_bytes(bytes(2048))
    return path


def test_the_settings_are_those_of_the_text_part() -> None:
    config = engine_gemma3.readable_config(CONFIG)
    assert (config["model_type"], config["hidden_size"]) == ("gemma3_text", 2560)
    assert config["rope_scaling"] == STRETCH
    assert config["quantization"] == CONFIG["quantization"]


def test_a_complete_model_keeps_its_image_part() -> None:
    config = engine_gemma3.readable_config({**CONFIG, "vision_config": {"patch_size": 14}})
    assert (config["model_type"], config["vision_config"]) == ("gemma3", {"patch_size": 14})
    assert config["text_config"]["rope_scaling"] == STRETCH


def test_the_engine_reads_the_model_and_knows_where_an_answer_ends(folder, monkeypatch) -> None:
    class Words:
        @classmethod
        def from_pretrained(cls, _path):
            return SimpleNamespace(convert_tokens_to_ids={"<end_of_turn>": 106}.get)

    class LanguageModel:
        def sanitize(self, weights):
            return {**weights, "language_model.lm_head.weight": "table"}

    utils = SimpleNamespace(load_config=lambda _path: CONFIG, AutoProcessor=None)
    monkeypatch.setitem(sys.modules, "mlx_vlm.utils", utils)
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.gemma3.language", SimpleNamespace(LanguageModel=LanguageModel))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=Words))
    engine_gemma3.install_in_mlx_vlm(folder)

    assert utils.load_config(folder)["model_type"] == "gemma3_text"
    assert utils.AutoProcessor.from_pretrained(folder).additional_eos_token_ids == (106,)
    words = {f"language_model.model.embed_tokens.{part}": part for part in ("weight", "scales", "biases")}
    weights = LanguageModel().sanitize(words)
    assert weights["language_model.lm_head.weight"] == "table"
    assert weights["language_model.lm_head.scales"] == "scales"
    assert weights["language_model.lm_head.biases"] == "biases"


# An ordinary one runs as a text model. Only the other engine gives its languages to one that translates.
@pytest.mark.parametrize(("template", "is_multimodal"), [("{{ messages }}", False), (LANGUAGES, True)])
def test_it_does_not_read_images_and_runs_where_it_can(folder, template, is_multimodal) -> None:
    (folder / "chat_template.jinja").write_text(template)
    assert model_reads_images("gemma") is False
    assert supports_multimodal_mode(folder) is is_multimodal


def test_the_pages_only_offer_texts(folder) -> None:
    (folder / "chat_template.jinja").write_text(LANGUAGES)
    InferenceInstance.objects.create(model_name="gemma", port=11440, status="RUNNING", launch_mode="MULTIMODAL")
    [model] = playground_models()
    assert (model["mode"], model["sees_images"]) == ("TRANSLATION", False)
    assert model_rows.model_kind("MULTIMODAL", reads_images=False, translates=True)["use"] == "Translate texts"
