"""Mistral 5: presets, included accelerator and documentation (MLX-143)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from orchestrator.model_registry import apply_registry_server_defaults
from orchestrator.native_mtp import folder_includes_mtp
from orchestrator.perf_profiles import build_mtp_assistant_suggestions, resolve_perf_profiles_for_model
from orchestrator.server_config_schema import validate_and_normalize_server_config
from orchestrator.server_manager import _build_launch_command
from orchestrator.ui_selectors import infer_hf_model_capabilities, main_mode

pytestmark = pytest.mark.ticket("MLX-143")

NATIVE = "NemoChonk-Nano-95B-A7B-Preview"
WITHOUT = "NemoChonk-Nano-95B-converted"


@pytest.fixture
def models(tmp_path, settings) -> Path:
    settings.MODELS_DIR = tmp_path

    def add(name: str, kind: str, about: tuple[str, dict], weights: list[str]) -> None:
        folder = tmp_path / name
        folder.mkdir()
        (folder / about[0]).write_text(json.dumps(about[1]))
        shard = f"{kind}-00001-of-00001.safetensors"
        (folder / shard).write_bytes(b"weights")
        (folder / f"{kind}.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(weights, shard)}))

    params = {"gdp": {"a": 1}, "hybrid_layer_pattern": "M-M*", "vision_encoder": {"hidden_size": 1}, "mtp": {"depth": 3}}
    add(NATIVE, "consolidated", ("params.json", params), ["layers.0.ffn.w1.weight", "mtp_layers.0.attention.wq.weight"])
    add(WITHOUT, "model", ("config.json", {"model_type": "mistral5", "vision_config": {}}), ["language_model.norm.weight"])
    return tmp_path


def _mtp(draft_model: str) -> dict:
    return {"advanced": {"draft_kind": "mtp", "draft_model": draft_model}}


@pytest.mark.ac("MLX-143:AC1")
@pytest.mark.ac("MLX-143:AC2")
def test_the_original_version_uses_its_own_accelerator(models) -> None:
    [profile] = resolve_perf_profiles_for_model(NATIVE, "MULTIMODAL")
    assert profile["label"] == "Fast generation (MTP), one request at a time"
    advanced = profile["server_config"]["advanced"]
    # Two words at a time: the fastest in every measure on the real model.
    assert advanced == {**_mtp(NATIVE)["advanced"], "draft_block_size": 2}
    config = validate_and_normalize_server_config("MULTIMODAL", profile["server_config"], model_name=NATIVE)
    command = _build_launch_command(str(models / NATIVE), 11500, "MULTIMODAL", config, NATIVE)
    assert command[command.index("--draft-kind") + 1] == "mtp"
    assert Path(command[command.index("--draft-model") + 1]).name == NATIVE
    assert "--trust-remote-code" not in command


@pytest.mark.ac("MLX-143:AC2")
def test_a_version_without_accelerator_is_not_offered_it(models) -> None:
    assert resolve_perf_profiles_for_model(WITHOUT, "MULTIMODAL") == []
    assert resolve_perf_profiles_for_model(NATIVE, "TEXT") == []
    assert build_mtp_assistant_suggestions([NATIVE, WITHOUT]) == {NATIVE: NATIVE}
    with pytest.raises(ValueError, match="does not include the accelerator"):
        validate_and_normalize_server_config("MULTIMODAL", _mtp(WITHOUT), model_name=WITHOUT)


@pytest.mark.ac("MLX-143:AC2")
def test_a_model_downloaded_again_is_read_again(models) -> None:
    assert folder_includes_mtp(NATIVE)
    index = models / NATIVE / "consolidated.safetensors.index.json"
    index.write_text('{"weight_map": {"norm.weight": "consolidated-00001-of-00001.safetensors"}}')
    os.utime(index, ns=(1, 1))
    assert not folder_includes_mtp(NATIVE)


@pytest.mark.ac("MLX-143:AC2")
def test_the_presets_leave_room_to_think() -> None:
    config = apply_registry_server_defaults("MULTIMODAL", NATIVE, {})
    assert (config["max_tokens"], config["registry"]["family_id"]) == (8192, "mistral5_vlm")
    assert not config.get("trust_remote_code")
    other = apply_registry_server_defaults("MULTIMODAL", "Mistral-Small-3.2-24B-4bit", {})
    assert (other.get("registry") or {}).get("family_id") != "mistral5_vlm"


@pytest.mark.ac("MLX-143:AC1")
def test_discover_recommends_vision() -> None:
    capabilities = infer_hf_model_capabilities(NATIVE, pipeline_tag="image-text-to-text", tags=["vLLM"])
    assert main_mode(capabilities) == "MULTIMODAL"


@pytest.mark.ac("MLX-143:AC3")
@pytest.mark.ac("MLX-143:AC4")
def test_the_documentation_covers_the_family(settings) -> None:
    root = Path(settings.BASE_DIR)
    assert "usage/gateway-runbooks/mistral5.md" in (root / "mkdocs.yml").read_text()
    assert "| Mistral 5 " in (root / "docs/usage/draft-mtp-compatibility-matrix.md").read_text()
    page = (root / "docs/usage/gateway-runbooks/mistral5.md").read_text()
    [pinned] = [line for line in (root / "requirements.txt").read_text().splitlines() if line.startswith("mlx-vlm==")]
    assert pinned in page
