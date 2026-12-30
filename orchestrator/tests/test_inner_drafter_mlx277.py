"""MLX-277: a model that carries its accelerator starts, with and without fast generation."""

from __future__ import annotations

import json
import logging
import types

import pytest

from orchestrator import engine_inner_drafter
from orchestrator.native_mtp import folder_includes_mtp, lacks_mtp
from orchestrator.perf_profiles import resolve_perf_profiles_for_model

pytestmark = pytest.mark.ticket("MLX-277")

GEMMA, QWEN = "gemma-4-26B-A4B-it-oQ4e-mtp", "Qwen3.8-27B-oQ4e-mtp"
QWEN_TYPES = ("qwen3_5", "qwen3_5_text")
SETTINGS = {"model_type": "gemma4_assistant", "backbone_hidden_size": 2816}


@pytest.fixture
def add(tmp_path, settings):
    settings.MODELS_DIR = tmp_path

    def _add(name, model_type, *weights, **text):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"model_type": model_type, "vision_config": {}, "text_config": text}))
        index = {"weight_map": dict.fromkeys(["language_model.model.norm.weight", *weights], "model.safetensors")}
        (folder / "model.safetensors.index.json").write_text(json.dumps(index))
        return folder

    return _add


@pytest.fixture
def engine(monkeypatch):
    class Model:
        def sanitize(self, weights):
            return sorted(weights)

    class MTPSplitter:
        output_model_type = "qwen3_5_mtp"

        def rename(self, tensors, _text):
            return {name.removeprefix("mtp."): value for name, value in tensors.items()}

        def quantization_from_source(self, _tensors, source_config):
            """As for Qwen3.5: the bits of the accelerator, without the start of its names."""
            bits = source_config.get("quantization")
            return bits and {name.removeprefix("mtp."): value for name, value in bits.items()}

        def prepare(self, _source, source_config):
            """As in mlx-vlm: the chosen weights, renamed, and their settings."""
            text = source_config["text_config"]
            chosen = {name: value for name, value in source_config["weights"].items() if self.select_keys(name, text)}
            weights = self.rename(chosen, text)
            bits = self.quantization_from_source(weights, source_config)
            return {"model_type": self.output_model_type, "text_config": text} | ({"quantization": bits} if bits else {}), weights

    split = types.SimpleNamespace(MTPSplitter=MTPSplitter, MTP_SPLITTERS=dict.fromkeys(QWEN_TYPES, "mlx_vlm.qwen:MTPSplitter"))
    modules = {
        "mlx_vlm.speculative.drafters.mtp_split": split, "mlx_vlm.qwen": split,
        "mlx_vlm.models.gemma4": types.SimpleNamespace(Model=Model),
    }
    monkeypatch.setattr(engine_inner_drafter.importlib, "import_module", modules.__getitem__)
    return types.SimpleNamespace(model=Model, split=split, modules=modules)


def _gemma(add):
    return add(GEMMA, "gemma4", "language_model.mtp.model.norm.weight", mtp_assistant_config=SETTINGS)


def test_ac5_the_model_starts_without_its_accelerator(add, engine):
    engine_inner_drafter.install_in_mlx_vlm(_gemma(add))

    assert engine.model().sanitize({"language_model.mtp.model.norm.weight": 1, "language_model.model.norm.weight": 2}) == [
        "language_model.model.norm.weight",
    ]


@pytest.mark.parametrize("compressed", [False, True])
def test_ac5_the_accelerator_is_read_from_the_same_files(add, engine, compressed):
    engine_inner_drafter.install_in_mlx_vlm(_gemma(add))
    module, name = engine.split.MTP_SPLITTERS["gemma4"].split(":")
    assert module == engine_inner_drafter.__name__
    weights = {"language_model.mtp.post.weight": 1, "language_model.model.norm.weight": 2}
    if compressed:
        weights["language_model.mtp.post.scales"] = 3
    bits = {"bits": 4, "language_model.mtp.post": {"bits": 8}}
    source = {"weights": weights, "text_config": {"mtp_assistant_config": SETTINGS}, "quantization": bits}

    config, chosen = getattr(engine_inner_drafter, name)().prepare("folder", source_config=source)

    assert set(chosen) == ({"post.weight", "post.scales"} if compressed else {"post.weight"})
    assert config == SETTINGS | ({"quantization": {"bits": 4, "post": {"bits": 8}}} if compressed else {})


def test_ac5_qwen_keeps_the_reader_of_the_engine(add, engine):
    engine_inner_drafter.install_in_mlx_vlm(add(QWEN, "qwen3_5", "language_model.mtp.fc.weight"))
    [name] = {engine.split.MTP_SPLITTERS[model_type].split(":")[1] for model_type in QWEN_TYPES}
    assert name == "InnerSplitter"
    weights = {"language_model.mtp.fc.weight": 1, "language_model.model.norm.weight": 2}
    source = {"weights": weights, "text_config": {}, "quantization": {"bits": 4, "language_model.mtp.fc": {"bits": 8}}}

    config, chosen = getattr(engine_inner_drafter, name)().prepare("folder", source_config=source)

    assert chosen == {"fc.weight": 1} and config["model_type"] == "qwen3_5_mtp"
    assert config["quantization"] == {"bits": 4, "fc": {"bits": 8}}


def test_ac5_the_other_models_and_engines_are_left_as_they_are(add, engine, caplog):
    engine_inner_drafter.install_in_mlx_vlm(add("gemma-4-31b-it-4bit", "gemma4"))
    engine_inner_drafter.install_in_mlx_vlm(add("Qwen3.8-9B-mtp", "qwen3_5", "mtp.fc.weight"))
    assert engine.split.MTP_SPLITTERS == dict.fromkeys(QWEN_TYPES, "mlx_vlm.qwen:MTPSplitter")

    del engine.modules["mlx_vlm.models.gemma4"].Model
    with caplog.at_level(logging.WARNING):
        engine_inner_drafter.install_in_mlx_vlm(_gemma(add))
    assert "it may not start" in caplog.text and "gemma4" not in engine.split.MTP_SPLITTERS


def test_ac5_fast_generation_is_offered_when_the_accelerator_is_there(add):
    _gemma(add)
    add(QWEN, "qwen3_5", "language_model.mtp.fc.weight")
    plain = add("Qwen3.8-27B-4bit", "qwen3_5"), add("gemma-4-26B-A4B-it-4bit", "gemma4")

    for name in (GEMMA, QWEN):
        [profile] = resolve_perf_profiles_for_model(name, "MULTIMODAL")
        assert profile["server_config"]["advanced"] == {"draft_kind": "mtp", "draft_model": name}
    for folder in plain:
        assert not folder_includes_mtp(folder.name) and resolve_perf_profiles_for_model(folder.name, "MULTIMODAL") == []
    # A Gemma 4 model may still be used with an accelerator in another folder.
    assert [lacks_mtp(folder) for folder in plain] == [True, False]
