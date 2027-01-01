"""The reasoning has one name and one form, in the options and in the specialized models (MLX-318)."""

from __future__ import annotations

import json

import pytest
from django.urls import reverse

from orchestrator.mcp.options import _changed_config, describe_options
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.reasoning_levels import reasoning_in_use
from orchestrator.server_config_schema import (
    config_fields_for_ui_json,
    parse_server_config_from_post,
    validate_and_normalize_server_config,
)

pytestmark = [pytest.mark.ticket("MLX-318"), pytest.mark.django_db]


def fields(mode: str) -> dict[str, dict]:
    return {field["name"]: field for field in json.loads(config_fields_for_ui_json())[mode]}


@pytest.fixture
def server(settings, tmp_path):
    """A model that can think or not, or one that always thinks."""
    settings.MODELS_DIR = str(tmp_path)

    def make(*, always: bool = False, mode: str = "MULTIMODAL", **config) -> InferenceInstance:
        folder = tmp_path / "Model"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"model_type": "mistral5" if always else "gemma4"}))
        return InferenceInstance.objects.create(
            model_name="Model", port=11440, status="STOPPED", launch_mode=mode, server_config={"model_id": "m", **config})
    return make


@pytest.mark.ac("MLX-318:AC1")
@pytest.mark.ac("MLX-318:AC2")
@pytest.mark.parametrize("mode", ["TEXT", "MULTIMODAL"])
def test_ac1_ac2_the_options_have_a_menu_called_reasoning(mode) -> None:
    field = fields(mode)["enable_thinking"]
    assert field["label"] == "Reasoning"
    assert [choice["label"] for choice in field["choices"]] == ["Off", "On"]


@pytest.mark.ac("MLX-318:AC2")
@pytest.mark.parametrize(("sent", "kept"), [("on", True), ("off", False)])
def test_ac2_the_choice_of_the_menu_is_saved(sent, kept) -> None:
    vision = parse_server_config_from_post({"config_enable_thinking": sent}, "MULTIMODAL", "m")
    text = parse_server_config_from_post({"config_enable_thinking": sent}, "TEXT", "m")
    assert vision["advanced"]["enable_thinking"] is kept
    assert text["advanced"]["chat_template_args"]["enable_thinking"] is kept


@pytest.mark.ac("MLX-318:AC3")
@pytest.mark.parametrize(("config", "in_use"), [
    ({}, "off"), ({"advanced": {"enable_thinking": True}}, "on"),
    ({"always": True}, "high"), ({"always": True, "reasoning_effort": "low"}, "low"),
])
def test_ac3_the_window_says_what_the_model_does(server, client, django_user_model, config, in_use) -> None:
    client.force_login(django_user_model.objects.create_user("reader"))
    instance = server(**config)
    answer = client.get(reverse("specialized", args=[instance.pk])).json()
    assert answer["reasoning_in_use"] == in_use


@pytest.mark.ac("MLX-318:AC4")
def test_ac4_the_limit_has_its_field_and_stays_in_the_advanced_part() -> None:
    assert "thinking_budget" in fields("MULTIMODAL")
    assert "thinking_budget" not in fields("TEXT")
    config = parse_server_config_from_post(
        {"config_enable_thinking": "off", "config_thinking_budget": "3072"}, "MULTIMODAL", "m")
    assert config["advanced"] == {"enable_thinking": False, "thinking_budget": 3072}
    assert "thinking_budget" not in config


@pytest.mark.ac("MLX-318:AC4")
def test_ac4_a_wrong_limit_is_refused_with_the_name_of_the_field() -> None:
    with pytest.raises(ValueError, match="Longest reasoning"):
        parse_server_config_from_post({"config_thinking_budget": "0"}, "MULTIMODAL", "m")


@pytest.mark.ac("MLX-318:AC5")
def test_ac5_saved_options_keep_their_effect(server) -> None:
    saved = {"enable_thinking": True, "thinking_budget": 3072}
    assert validate_and_normalize_server_config("MULTIMODAL", {"advanced": saved}, "m")["advanced"] == saved
    assert reasoning_in_use(server(advanced=saved)) == "on"


@pytest.mark.ac("MLX-318:AC5")
def test_ac5_an_assistant_sets_them_as_before(server) -> None:
    instance = server()
    rows = {row["name"]: row for row in describe_options(instance)["options"]}
    assert (rows["enable_thinking"]["type"], rows["enable_thinking"]["value"]) == ("bool", False)
    assert "choices" not in rows["enable_thinking"]
    assert rows["thinking_budget"]["type"] == "number"
    changed = _changed_config(instance, {"enable_thinking": True, "thinking_budget": 2048})
    assert changed["advanced"] == {"enable_thinking": True, "thinking_budget": 2048}
    assert "thinking_budget" not in _changed_config(instance, {"thinking_budget": None})["advanced"]


def test_the_end_of_a_link_asks_first(admin_client) -> None:
    link = MacLink.objects.create(role=MacLink.MAIN, name="Studio", address="192.0.2.1", port=11383, certificate="x")
    page = admin_client.get(reverse("settings_macs")).content.decode()
    assert f"End the link with {link.name}?" in page
    assert 'id="confirm-sheet"' in page


def test_the_mac_app_still_recognizes_the_sign_in_page(client) -> None:
    # Words read by desktop/Sources/NadirCore/Dashboard.swift before it starts Nadir, and while it runs.
    html = client.get(reverse("login")).content.decode()
    assert "Nadir MLX" in html
    assert "<title>Sign in — Nadir-MLX</title>" in html
