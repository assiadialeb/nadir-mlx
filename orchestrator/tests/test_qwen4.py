"""Qwen4: presets, included accelerator and code of the model (MLX-142)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy
import pytest
from django.urls import reverse
from safetensors.numpy import save_file

from orchestrator.model_registry import apply_registry_server_defaults
from orchestrator.native_mtp import folder_includes_mtp, needs_model_code
from orchestrator.perf_profiles import build_mtp_assistant_suggestions, resolve_perf_profiles_for_model
from orchestrator.server_config_schema import build_default_server_config, validate_and_normalize_server_config
from orchestrator.server_manager import _build_launch_command
from orchestrator.ui_selectors import infer_hf_model_capabilities, main_mode

pytestmark = pytest.mark.ticket("MLX-142")

FAST = "Qwen3.8-Flash-Next-4bit-mtp"
PLAIN = "Qwen4-35B-A3B-4bit"
WITH_CODE = "Qwen4-35B-A3B-oQ6e-mtp"


@pytest.fixture
def models(tmp_path, settings) -> Path:
    settings.MODELS_DIR = tmp_path

    def add(name: str, model_type: str, weights: list[str], *, template: bool = True, code: bool = False) -> None:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"model_type": model_type, "vision_config": {}}))
        shard = "model-00001-of-00001.safetensors"
        (folder / shard).write_bytes(b"weights")
        index = {"weight_map": dict.fromkeys(weights, shard)}
        (folder / "model.safetensors.index.json").write_text(json.dumps(index))
        tokenizer = {"auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}} if code else {}
        (folder / "tokenizer_config.json").write_text(json.dumps(tokenizer))
        if template:
            (folder / "chat_template.jinja").write_text("{{ messages }}")

    add(FAST, "qwen4_exp", ["language_model.model.norm.weight", "mtp.fc_hidden.weight"])
    add(PLAIN, "qwen4_moe", ["language_model.model.norm.weight"])
    add(WITH_CODE, "qwen4_moe", ["model.mtp.norm.weight"], template=False, code=True)
    add("Other-MTP-4bit", "llama", ["mtp.norm.weight"], template=False, code=True)
    return tmp_path


def _mtp(draft_model: str) -> dict:
    return {"advanced": {"draft_kind": "mtp", "draft_model": draft_model}}


@pytest.mark.ac("MLX-142:AC1")
def test_the_code_of_the_model_is_passed_only_when_allowed(models) -> None:
    def command(allowed: bool) -> list[str]:
        config = validate_and_normalize_server_config("MULTIMODAL", {"trust_remote_code": allowed}, model_name=WITH_CODE)
        return _build_launch_command(str(models / WITH_CODE), 11500, "MULTIMODAL", config, WITH_CODE)

    assert any("mlx_vlm_launcher" in part for part in command(True))
    assert "--trust-remote-code" in command(True)
    assert "--trust-remote-code" not in command(False)


@pytest.mark.ac("MLX-142:AC1")
def test_only_the_models_that_need_their_code_say_so(models) -> None:
    assert [name for name in sorted(path.name for path in models.iterdir()) if needs_model_code(name)] == [WITH_CODE]
    assert not needs_model_code("../outside")


@pytest.mark.ac("MLX-142:AC2")
def test_a_model_that_includes_its_accelerator_uses_itself(models) -> None:
    [profile] = resolve_perf_profiles_for_model(FAST, "MULTIMODAL")
    assert profile["label"] == "Fast generation (MTP)"
    assert profile["server_config"] == _mtp(FAST)
    config = validate_and_normalize_server_config("MULTIMODAL", profile["server_config"], model_name=FAST)
    command = _build_launch_command(str(models / FAST), 11500, "MULTIMODAL", config, FAST)
    assert command[command.index("--draft-kind") + 1] == "mtp"
    assert Path(command[command.index("--draft-model") + 1]).name == FAST


@pytest.mark.ac("MLX-142:AC2")
def test_a_model_without_accelerator_is_not_offered_it(models) -> None:
    assert resolve_perf_profiles_for_model(PLAIN, "MULTIMODAL") == []
    assert resolve_perf_profiles_for_model(FAST, "TEXT") == []
    names = [path.name for path in models.iterdir()]
    assert build_mtp_assistant_suggestions(names) == {FAST: FAST, WITH_CODE: WITH_CODE}
    with pytest.raises(ValueError, match="does not include the accelerator"):
        validate_and_normalize_server_config("MULTIMODAL", _mtp(PLAIN), model_name=PLAIN)


@pytest.mark.ac("MLX-142:AC2")
def test_an_accelerator_split_by_hand_is_accepted(models) -> None:
    split = models / "Qwen4-35B-A3B-mtp-split-4bit"
    split.mkdir()
    (split / "config.json").write_text('{"model_type": "qwen4_exp_mtp"}')
    config = validate_and_normalize_server_config("MULTIMODAL", _mtp(split.name), model_name=PLAIN)
    assert config["advanced"]["draft_model"] == split.name


@pytest.mark.ac("MLX-142:AC2")
def test_a_model_in_a_single_file_is_read_too(models) -> None:
    folder = models / FAST
    (folder / "model.safetensors.index.json").unlink()
    assert not folder_includes_mtp(FAST)
    save_file({"mtp.norm.weight": numpy.zeros(1, dtype=numpy.float32)}, folder / "model.safetensors")
    assert folder_includes_mtp(FAST)
    (folder / "config.json").write_text("[]")
    assert not folder_includes_mtp("../outside")


@pytest.mark.ac("MLX-142:AC3")
@pytest.mark.parametrize(("name", "pipeline"), [
    (PLAIN, "image-text-to-text"), (WITH_CODE, "image-text-to-text"), (FAST, "image-text-to-text"),
    ("Qwen4-35B-A3B-4bit-text", "text-generation"), (PLAIN, ""),
])
def test_discover_recommends_vision(name, pipeline) -> None:
    capabilities = infer_hf_model_capabilities(name, pipeline_tag=pipeline, tags=["mlx", "qwen4_moe"])
    assert main_mode(capabilities) == "MULTIMODAL"
    assert not capabilities["supports_text"]


@pytest.mark.ac("MLX-142:AC5")
@pytest.mark.parametrize("name", [PLAIN, WITH_CODE, FAST])
def test_the_presets_leave_room_to_think(name) -> None:
    config = apply_registry_server_defaults("MULTIMODAL", name, {})
    assert config["max_tokens"] == 8192
    assert config["registry"]["family_id"] == "qwen4_vlm"
    assert not config.get("trust_remote_code")
    assert "max_kv_size" not in config
    assert build_default_server_config("MULTIMODAL", name)["max_tokens"] == 8192


@pytest.mark.parametrize("name", ["Qwen3-4B-Instruct-4bit", "Qwen3.5-122B-A10B-4bit", "Qwen3-VL-4B-Instruct-4bit"])
def test_the_other_qwen_models_keep_their_presets(name) -> None:
    assert (apply_registry_server_defaults("MULTIMODAL", name, {}).get("registry") or {}).get("family_id") != "qwen4_vlm"


@pytest.mark.django_db
@pytest.mark.ac("MLX-142:AC2")
def test_the_page_knows_both(models, client, django_user_model) -> None:
    client.force_login(django_user_model.objects.create_user("reader"))
    data = client.get(reverse("servers")).context["page_data"]
    assert data["needCode"] == [WITH_CODE]
    assert data["mtpAssistants"] == {FAST: FAST, WITH_CODE: WITH_CODE}
    assert FAST in data["profiles"]["MULTIMODAL"]


@pytest.mark.ac("MLX-142:AC4")
def test_the_runbook_is_published(settings) -> None:
    root = Path(settings.BASE_DIR)
    assert "usage/gateway-runbooks/qwen4.md" in (root / "mkdocs.yml").read_text()
    page = (root / "docs/usage/gateway-runbooks/qwen4.md").read_text()
    assert '"draft_kind": "mtp"' in page
    assert "mlx_vlm.split_mtp" in page
