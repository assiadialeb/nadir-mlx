"""A text model that only mlx-vlm knows, and the three levels of support (MLX-194)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

import pytest
import requests
from django.contrib.auth import get_user_model
from django.urls import reverse

from orchestrator import downloader, model_support
from orchestrator.gateway.protocol.ollama_translate import ollama_capabilities_for_mode
from orchestrator.gateway.router import GatewayRouteError, GatewayTarget
from orchestrator.gateway.selectors import list_running_gateway_models
from orchestrator.gateway.services.chat_proxy import validate_chat_target
from orchestrator.model_check import capabilities
from orchestrator.model_rows import build_rows
from orchestrator.model_utils import engines_know, get_model_capabilities, model_reads_images
from orchestrator.models import InferenceInstance, ModelDownload
from orchestrator.playground import chat_request, playground_models
from orchestrator.server_manager import _validated_model_path
from orchestrator.ui_selectors import (
    apply_installed_models_filters,
    list_installed_models,
    main_mode,
    parse_hf_model_from_api,
)
from orchestrator.views import _launch_mode_ui_label

pytestmark = pytest.mark.ticket("MLX-194")

NEW_TEXT = {"model_type": "newtext", "architectures": ["NewTextForCausalLM"]}
NEW_VISION = {"model_type": "newtext", "architectures": ["NewForConditionalGeneration"], "vision_config": {"depth": 2}}
# The same family without its image part. It still names the tokens of the images.
NO_IMAGES = {
    "model_type": "newtext", "architectures": ["NewForConditionalGeneration"],
    "text_config": {"hidden_size": 8}, "image_token_id": 7,
}
BOTH = {"model_type": "bothknow", "architectures": ["BothForCausalLM"]}
NOBODY = {"model_type": "mystery", "architectures": ["MysteryForCausalLM"]}


@pytest.fixture(autouse=True)
def engines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """mlx-lm knows ``bothknow``, mlx-vlm knows it too, with ``newtext`` and ``detector``."""
    models = tmp_path / "mlx_vlm" / "models"
    drafters = tmp_path / "mlx_vlm" / "drafters"
    models.mkdir(parents=True)
    drafters.mkdir()
    for name in ("newtext", "bothknow", "detector"):
        (models / f"{name}.py").write_text("raise RuntimeError('must not be imported')\n")
    (drafters / "helper.py").write_text("raise RuntimeError('must not be imported')\n")

    def lm_classes(config: dict) -> None:
        if config["model_type"] != "bothknow":
            raise ValueError("Model type not supported.")

    def no_embedding(config: dict) -> None:
        raise ValueError("Model type not supported.")

    packages: dict[str, dict[str, Any]] = {
        "mlx_vlm": {"__path__": [str(models.parent)]},
        "mlx_vlm.models": {"__path__": [str(models)]},
        "mlx_vlm.speculative": {"__path__": []},
        "mlx_vlm.speculative.drafters": {"__path__": [str(drafters)]},
        "mlx_vlm.utils": {"get_model_type": lambda config: config["model_type"]},
        "mlx_lm": {},
        "mlx_lm.utils": {"_get_classes": lm_classes},
        "mlx_embeddings": {},
        "mlx_embeddings.utils": {"_get_model_arch": no_embedding},
    }
    for name, attributes in packages.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(model_support, "_configs", {})


@pytest.fixture
def add(tmp_path: Path, settings):
    """Put a very small model on the disk."""
    settings.MODELS_DIR = tmp_path / "installed"
    settings.MODELS_DIR.mkdir()

    def _add(name: str, config: dict[str, Any]) -> str:
        folder = settings.MODELS_DIR / name
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(config))
        (folder / "model.safetensors").write_bytes(b"w")
        return name
    return _add


def _server(name: str, mode: str = "MULTIMODAL") -> InferenceInstance:
    return InferenceInstance.objects.create(
        model_name=name, port=11440, launch_mode=mode, status="RUNNING", server_config={"model_id": "writer"},
    )


# --- The engine ---


@pytest.mark.ac("MLX-194:AC1")
@pytest.mark.parametrize("config", [NEW_TEXT, NO_IMAGES, {"model_type": "newtext", "text_config": {}}])
def test_a_text_model_that_only_the_second_engine_knows_can_start(add, config: dict) -> None:
    name = add("Writer-4B", config)
    can = get_model_capabilities(name)
    assert (can["supports_text"], can["supports_multimodal"]) == (False, True)
    # Nadir chooses: the page starts it with this kind of server.
    assert main_mode(can) == "MULTIMODAL"
    assert _validated_model_path(name, "MULTIMODAL").endswith(name)


@pytest.mark.ac("MLX-194:AC2")
def test_the_first_engine_stays_the_first_choice(add) -> None:
    can = get_model_capabilities(add("Both-4B", BOTH))
    assert (can["supports_text"], can["supports_multimodal"]) == (True, False)
    assert main_mode(can) == "TEXT"


@pytest.mark.ac("MLX-194:AC1")
@pytest.mark.parametrize("config", [
    NOBODY,
    {"model_type": "helper", "architectures": ["HelperForCausalLM"]},  # An accelerator is not a model.
    {"model_type": "detector", "architectures": ["ObjectDetector"]},  # It does not write.
    {**NEW_TEXT, "audio_config": {}},  # Not only text.
    {**NEW_TEXT, "model_file": "code.py"},  # The code of a model never runs by itself.
    {"architectures": ["NewTextForCausalLM"]},
])
def test_other_models_are_not_offered(add, config: dict) -> None:
    assert not get_model_capabilities(add("Other-4B", config))["supports_multimodal"]


def test_without_the_second_engine_nothing_is_promised(add, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "mlx_vlm.utils", None)
    assert not get_model_capabilities(add("Writer-4B", NEW_TEXT))["supports_multimodal"]


# --- No image ---


@pytest.mark.ac("MLX-194:AC3")
def test_only_a_model_with_an_image_part_reads_images(add) -> None:
    assert model_reads_images(add("Vision-4B", NEW_VISION))
    assert not model_reads_images(add("Writer-4B", NEW_TEXT))
    assert not model_reads_images(add("Half-4B", NO_IMAGES))
    # Without its files, or with a name that is not one, nothing is ruled out.
    assert model_reads_images("Gone-4B")
    assert model_reads_images("../no")


@pytest.mark.ac("MLX-194:AC3")
@pytest.mark.django_db
def test_the_pages_call_it_a_text_model(add) -> None:
    server = _server(add("Writer-4B", NEW_TEXT))
    models = list_installed_models()
    row = build_rows(models, [server])["available"][0]
    assert (row["kind"], row["icon"], row["mode"]) == ("Text", "TEXT", "MULTIMODAL")
    assert "vision" not in row["api_path"]
    assert [item["name"] for item in apply_installed_models_filters(models, capability="TEXT")] == ["Writer-4B"]
    assert apply_installed_models_filters(models, capability="MULTIMODAL") == []
    assert _launch_mode_ui_label("MULTIMODAL", "Writer-4B") == "Text (mlx_vlm)"
    assert "images" not in str(row["check"]["rows"])


@pytest.mark.ac("MLX-194:AC3")
@pytest.mark.django_db
def test_the_playground_takes_no_picture(add) -> None:
    server = _server(add("Writer-4B", NEW_TEXT))
    assert playground_models()[0]["mode"] == "TEXT"
    question = {"role": "user", "text": "Hi", "images": ["data:image/png;base64,AA=="]}
    assert chat_request({"messages": [question]}, server)["messages"][-1]["content"] == "Hi"


@pytest.mark.ac("MLX-194:AC3")
def test_a_request_with_an_image_gets_a_clear_error() -> None:
    target = GatewayTarget("writer", 1, "MULTIMODAL", "127.0.0.1", 11440, "writer", "/v1/chat/completions", reads_images=False)
    text = {"type": "text", "text": "What is it?"}
    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    validate_chat_target(target, {"messages": [{"role": "user", "content": [text]}]}, "chat")
    with pytest.raises(GatewayRouteError) as refused:
        validate_chat_target(target, {"messages": [{"role": "user", "content": [text, picture]}]}, "chat")
    assert refused.value.status_code == 400
    assert "'writer' only reads text" in refused.value.message


@pytest.mark.ac("MLX-194:AC3")
@pytest.mark.django_db
def test_the_apps_know_that_it_reads_no_image(add) -> None:
    server = _server(add("Writer-4B", NEW_TEXT))
    assert capabilities(server, {})["images"] is False
    listed = list_running_gateway_models()["data"][0]["metadata"]
    assert listed["nadir"]["reads_images"] is False
    assert "vision" not in ollama_capabilities_for_mode("TEXT")


@pytest.mark.ac("MLX-194:AC3")
@pytest.mark.django_db
def test_ollama_apps_do_not_see_a_vision_model(add) -> None:
    from fastapi.testclient import TestClient

    from orchestrator.gateway.app import create_app
    with patch("orchestrator.gateway.services.ollama_proxy.get_gateway_model") as found:
        for reads_images, expected in ((False, False), (True, True)):
            found.return_value = {"metadata": {"launch_mode": "MULTIMODAL", "nadir": {"reads_images": reads_images}}}
            shown = TestClient(create_app(), base_url="http://127.0.0.1").post("/api/show", json={"model": "writer"}).json()
            assert ("vision" in shown["capabilities"]) == expected


# --- The three levels ---


@pytest.mark.ac("MLX-194:AC5")
@pytest.mark.django_db
def test_the_models_page_shows_the_level(add, client) -> None:
    add("gemma-4-new-4bit", {**NEW_VISION})
    add("Writer-4B", NEW_TEXT)
    add("Mystery-4B", NOBODY)
    levels = {model["name"]: model["support"] for model in list_installed_models()}
    assert levels == {"gemma-4-new-4bit": "tuned", "Writer-4B": "safe", "Mystery-4B": "none"}

    client.force_login(get_user_model().objects.create_user("support-user", is_staff=True))
    page = client.get(reverse("servers")).content.decode()
    assert "Tuned for Nadir" in page and "Works with safe settings" in page
    assert "<strong>Not supported.</strong>" in page and "<code>mystery</code>" in page


@pytest.mark.ac("MLX-194:AC5")
def test_every_tuned_family_exists_and_has_its_own_settings() -> None:
    for family in model_support.TUNED_FAMILIES:
        assert model_support.get_registry_family(family)["server_config"]


@pytest.mark.ac("MLX-194:AC4")
@pytest.mark.parametrize(("name", "mode", "config", "level"), [
    ("gemma-4-new", "MULTIMODAL", NEW_VISION, "tuned"),
    ("Both-4B", "TEXT", BOTH, "safe"),
    ("Writer-4B", "TEXT", NEW_TEXT, "safe"),
    ("Mystery-4B", "TEXT", NOBODY, "none"),
    ("gemma-4-new", "MULTIMODAL", NOBODY, "none"),
    ("Hidden-4B", "TEXT", {}, "unknown"),
    ("Detector", "TEXT", {"model_type": "detector"}, "unknown"),
    ("Odd-ears", "TEXT", {"model_type": "whisper"}, "unknown"),
    ("Flux-1.lite", "IMAGE", {}, "tuned"),
    ("Painter", "IMAGE", NOBODY, "unknown"),
])
def test_the_level_before_a_download(name: str, mode: str, config: dict, level: str) -> None:
    assert model_support.hub_support(name, mode, config) == level


@pytest.mark.ac("MLX-194:AC5")
def test_a_known_architecture_in_another_format_promises_nothing() -> None:
    assert model_support.hub_support("Both-4B-GGUF", "TEXT", BOTH, is_mlx=False) == "unknown"
    assert model_support.hub_support("Mystery-GGUF", "TEXT", NOBODY, is_mlx=False) == "none"


def test_the_engines_that_know_an_architecture() -> None:
    assert engines_know(BOTH) == ["mlx-lm", "mlx-vlm"]
    assert engines_know(NOBODY) == []


# --- Discover ---


def _payload(repo_id: str, config: dict | None, **values: Any) -> dict[str, Any]:
    payload = {"id": repo_id, "tags": ["mlx"], "pipeline_tag": "text-generation", **values}
    return payload | ({} if config is None else {"config": {**config, "tokenizer_config": {"chat_template": "x" * 99}}})


@pytest.mark.ac("MLX-194:AC4", "MLX-194:AC5")
@pytest.mark.django_db
def test_discover_shows_the_level_and_refuses(client, mocker) -> None:
    asked = mocker.patch("orchestrator.ui_selectors.huggingface_get")
    asked.return_value.json.return_value = [
        _payload("maker/Both-4B", BOTH), _payload("maker/Mystery-4B", NOBODY), _payload("maker/Hidden-4B", None),
    ]
    one_by_one = mocker.patch.object(model_support, "huggingface_get")
    client.force_login(get_user_model().objects.create_user("hub-user", is_staff=True))
    page = client.get(reverse("models"), {"tab": "hub"}).content.decode()
    cards = {card.split("<")[0].split(">")[-1]: card for card in page.split('class="hub-name"')[1:]}
    assert "Works with safe settings" in cards["Both-4B"] and "Get Both-4B" in cards["Both-4B"]
    assert "Support not known" in cards["Hidden-4B"] and "Get Hidden-4B" in cards["Hidden-4B"]
    assert "No engine of Nadir knows its architecture: mystery." in cards["Mystery-4B"]
    assert "Get Mystery-4B" not in cards["Mystery-4B"]
    # The architecture came with the search.
    assert asked.call_args.kwargs["params"]["expand"].count("config") == 1
    one_by_one.assert_not_called()
    assert model_support.hub_config("maker/Both-4B") == BOTH


@pytest.mark.ac("MLX-194:AC3")
@pytest.mark.django_db
def test_discover_does_not_promise_images_for_a_text_version() -> None:
    text = parse_hf_model_from_api(_payload("maker/Qwen4-Text-4B", NEW_TEXT), {})
    assert (main_mode(text), text["reads_images"]) == ("MULTIMODAL", False)
    vision = _payload("maker/Qwen4-4B", NEW_VISION, pipeline_tag="image-text-to-text")
    assert parse_hf_model_from_api(vision, {})["reads_images"]


@pytest.fixture
def no_download(add, mocker):
    mocker.patch.object(downloader, "assert_available")
    return mocker.patch.object(downloader.threading, "Thread")


@pytest.mark.ac("MLX-194:AC4")
@pytest.mark.django_db
def test_a_model_that_no_engine_knows_is_not_downloaded(no_download, mocker) -> None:
    ask = mocker.patch.object(model_support, "huggingface_get")
    ask.return_value.ok = True
    ask.return_value.json.return_value = {"config": NOBODY}
    for _ in range(2):
        with pytest.raises(ValueError, match="No engine of Nadir knows its architecture: mystery"):
            downloader.start_model_download("maker/Mystery-4B")
    # One request for each model, then the answer is kept.
    ask.assert_called_once()
    no_download.assert_not_called()
    assert not ModelDownload.objects.exists()


@pytest.mark.ac("MLX-194:AC4")
@pytest.mark.django_db
@pytest.mark.parametrize("answer", ["not found", "no network"])
def test_a_model_whose_architecture_cannot_be_read_is_downloaded(no_download, mocker, answer: str) -> None:
    ask = mocker.patch.object(model_support, "huggingface_get")
    ask.return_value.ok = False
    if answer == "no network":
        ask.side_effect = requests.ConnectionError
    assert downloader.start_model_download("maker/Hidden-4B").status == "DOWNLOADING"
    no_download.assert_called_once()


@pytest.mark.django_db
def test_nothing_is_asked_for_a_model_that_makes_images(no_download, mocker) -> None:
    ask = mocker.patch.object(model_support, "huggingface_get")
    downloader.start_model_download("maker/Flux-1.lite-8B")
    ask.assert_not_called()


def test_the_memory_of_the_architectures_has_a_limit(monkeypatch) -> None:
    monkeypatch.setattr(model_support, "_MOST_KEPT", 1)
    model_support.remember_configs([_payload("a/one", BOTH), _payload("a/two", BOTH)])
    model_support.remember_configs([_payload("a/three", {"model_type": "x"})])
    assert model_support._configs == {"a/three": {"model_type": "x"}}
