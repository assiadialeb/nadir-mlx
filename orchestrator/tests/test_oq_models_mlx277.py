"""MLX-277: Nadir reads the compression of oQ models, and says it cannot run an oQh model."""

from __future__ import annotations

import json

import pytest

from orchestrator import mac_model_fit, model_support, oq_format, server_manager
from orchestrator.discover_page import discover_context
from orchestrator.ui_selectors import _extract_quantization_bits, list_installed_models, parse_hf_model_from_api

pytestmark = pytest.mark.ticket("MLX-277")

GIB = 1024**3
LEVELS = ("2", "2.5", "2.7", "3", "3.5", "4", "5", "6", "8")


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("ending", ["", "e", "-mtp", "e-mtp", "e-fp16"])
def test_ac1_the_bits_of_every_level_are_read(level, ending):
    assert _extract_quantization_bits(f"Qwen4-35B-A3B-oQ{level}{ending}") == float(level)


@pytest.mark.parametrize(
    ("name", "bits"),
    [("Qwen4-35B-4bit", 4), ("Qwen4-35B-8bit-mtp", 8), ("a-fp16", 16), ("a-fp32", 32), ("a-q4", 4), ("a-Q8", 8), ("a", 16), ("coq4-7B", 4)],
)
def test_ac1_the_other_names_are_read_as_before(name, bits):
    assert _extract_quantization_bits(name) == bits and oq_format.oq_level(name) == ""


def _found(name: str, billions: float = 27, config: dict | None = None) -> dict:
    profile = mac_model_fit.MacHardwareProfile(
        total_ram_bytes=48 * GIB, chip_label="Apple M4 Pro", bandwidth_class="medium", is_apple_silicon=True,
    )
    payload = {
        "id": f"someone/{name}", "tags": ["mlx"], "safetensors": {"total": int(billions * 1e9)},
        "config": config or {"model_type": "qwen3"},
    }
    return parse_hf_model_from_api(payload, {}, profile=profile)


@pytest.mark.django_db
def test_ac2_the_memory_follows_the_level():
    small, medium, whole = (_found(f"Qwen3.8-27B{end}")["mac_footprint_bytes"] for end in ("-oQ2.7e", "-oQ6e", ""))
    weight = 27e9 / 8 * 1.15

    assert medium - small == pytest.approx(3.3 * weight, rel=0.01)
    assert whole - medium == pytest.approx(10 * weight, rel=0.01)
    assert _found("Qwen3.8-27B-oQ4e")["mac_fit_tier"] != "too_large"


@pytest.mark.django_db
def test_ac3_discover_shows_the_level():
    models = [_found("Qwen3.8-27B-oQ3.5e-mtp"), _found("Qwen3.8-27B-6bit")]
    facts = [dict(card["facts"]) for card in discover_context(models)["cards"]]

    assert models[0]["bits"] == "oQ3.5e"
    assert [fact["Compression"] for fact in facts] == ["oQ3.5e", "6-bit"]


def _install(folder, name: str, **config) -> str:
    (folder / name).mkdir()
    (folder / name / "config.json").write_text(json.dumps({"model_type": "qwen3"} | config))
    (folder / name / "model.safetensors").write_bytes(b"w")
    return str(folder / name)


@pytest.mark.django_db
def test_ac3_ac4_the_installed_models_show_it_too(tmp_path, settings):
    settings.MODELS_DIR = tmp_path
    _install(tmp_path, "Qwen3.8-27B-oQ4e")
    _install(tmp_path, "Renamed", omlx_oqh={"version": 1})

    fine, refused = sorted(list_installed_models(), key=lambda model: model["refusal"])

    assert (fine["oq_level"], fine["refusal"], fine["has_launch_mode"]) == ("oQ4e", "", True)
    assert (refused["refusal"], refused["has_launch_mode"]) == (oq_format.CANNOT_READ, False)
    assert refused["support"] == model_support.NOT_SUPPORTED


@pytest.mark.django_db
@pytest.mark.parametrize(("name", "config"), [
    ("Qwen3.8-27B-oQ4h", {"model_type": "qwen3"}), ("Qwen3.8-27B", {"model_type": "qwen3", "omlx_oqh": {"version": 1}}),
])
def test_ac4_an_oqh_model_is_refused_before_its_download(name, config):
    model = _found(name, config=config)
    card = discover_context([model])["cards"][0]

    assert card["refusal"] == oq_format.CANNOT_READ and not card["can_get"]
    with pytest.raises(ValueError, match="can only be read by the app that made it"):
        model_support.refuse_unknown_architecture(model["repo_id"], "TEXT")


@pytest.mark.parametrize("mode", ["TEXT", "MULTIMODAL"])
def test_ac4_an_oqh_model_does_not_start(tmp_path, mode):
    path = _install(tmp_path, "Renamed", omlx_oqh={"version": 1})

    with pytest.raises(ValueError, match="can only be read by the app that made it"):
        server_manager._prepare_model_for_launch(path, mode)
