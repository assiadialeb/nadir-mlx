"""The “Connect an app” window: settings to copy for each model (MLX-203)."""

from __future__ import annotations

import json
import re
from html import unescape
from pathlib import Path

import pytest
import yaml

from orchestrator import app_connections
from orchestrator.app_connections import APPS, KEY_PLACEHOLDER, NO_KEY, AddressError, Connection, address_for
from orchestrator.gateway.middleware import gateway_allowed_hosts
from orchestrator.models import InferenceInstance

pytestmark = pytest.mark.ticket("MLX-203")

RECIPES = Path(__file__).resolve().parents[2] / "docs/usage/integration-recipes.md"
KEY = "nadir-the-real-key"
CODING_APPS = ("opencode", "cline", "continue", "zed", "claude-code")
APP = {app.key: app for app in APPS}


@pytest.fixture(autouse=True)
def nadir(monkeypatch, settings):
    """This Mac only, on the usual port, with a key and a model that suits every app."""
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", KEY)
    settings.NADIR_GATEWAY_HOST = "127.0.0.1"
    settings.NADIR_GATEWAY_PORT = 11380
    settings.NADIR_GATEWAY_ALLOWED_HOSTS = ""
    monkeypatch.setattr(app_connections, "can_use_tools", lambda name: True)
    monkeypatch.setattr(app_connections, "context_tokens", lambda instance: 262_144)
    monkeypatch.setattr("orchestrator.answer_defaults.longest_answer", lambda name, config=None: 8192)


@pytest.fixture
def network(settings):
    settings.NADIR_GATEWAY_HOST = "0.0.0.0"
    settings.NADIR_GATEWAY_ALLOWED_HOSTS = "127.0.0.1, studio.local,192.168.1.20,*.example.com,host.docker.internal"


@pytest.fixture
def server(db) -> InferenceInstance:
    special = [{"name": "qwen-code", "system_prompt": "Secret rules."}, {"name": "qwen-short", "max_tokens": 900}]
    return InferenceInstance.objects.create(
        model_name="Qwen", port=11400, launch_mode="MULTIMODAL", status="RUNNING",
        server_config={"model_id": "qwen", "gateway_aliases": ["old-name"], "specialized": special},
    )


@pytest.fixture
def page(client, django_user_model):
    client.force_login(django_user_model.objects.create_user("u"))
    return client


def ask(page, server, status: int = 200, **choices) -> str:
    fields = {"server": server.pk if server else "", "name": "qwen-code", "app": "opencode", "place": "mac", **choices}
    answer = page.post("/servers/connect/", fields)
    assert answer.status_code == status
    return unescape(answer.content.decode())


def example(address: str = "http://127.0.0.1:11380", **values) -> Connection:
    return Connection(**{
        "model": "qwen-code", "address": address, "key": KEY_PLACEHOLDER, "longest_answer": 8192,
        "context": 262_144, "has_tools": True, "sees_images": True, **values,
    })


# AC1: where the window opens


@pytest.mark.ac("MLX-203:AC1")
def test_each_chat_model_and_each_specialized_name_opens_the_window(page, server, monkeypatch) -> None:
    InferenceInstance.objects.create(model_name="Voice", port=11401, launch_mode="TTS", status="RUNNING", server_config={})
    models = [
        {"name": "Qwen", "is_vlm": True}, {"name": "New", "is_text": True}, {"name": "Voice"},
    ]
    installed = [{"disk_size_bytes": 1, "disk_size_label": "1 GB", "has_launch_mode": True, **model} for model in models]
    monkeypatch.setattr("orchestrator.views.list_installed_models", lambda: installed)
    html = page.get("/servers/").content.decode()
    assert set(re.findall(r'data-connect="([^"]+)"', html)) == {"qwen", "qwen-code", "qwen-short", "New"}
    assert 'aria-label="Connect an app to qwen-code"' in html
    assert 'id="connect-sheet"' in html


@pytest.mark.ac("MLX-203:AC1")
def test_a_model_that_never_ran_has_its_settings_too(page, db, monkeypatch) -> None:
    monkeypatch.setattr("orchestrator.app_connection_views.get_downloaded_models", lambda: ["New"])
    html = ask(page, None, model="New", mode="TEXT", name="New")
    assert '"model": "nadir/New"' in html
    assert "This model is off. Turn it on in Models" in html
    ask(page, None, 404, model="Gone", mode="TEXT", name="Gone")
    ask(page, None, 404, model="New", mode="TTS", name="New")


@pytest.mark.ac("MLX-203:AC1")
def test_only_what_exists_and_only_for_an_account(page, server, client) -> None:
    ask(page, server, 404, name="unknown")
    ask(page, server, 404, app="unknown")
    InferenceInstance.objects.filter(pk=server.pk).update(launch_mode="TTS")
    ask(page, server, 404)
    client.logout()
    ask(client, server, 302)


# AC2, AC3, AC9: the apps and their settings


@pytest.mark.ac("MLX-203:AC2")
@pytest.mark.ac("MLX-203:AC9")
def test_the_apps_of_this_version_come_from_one_list(page, server) -> None:
    assert [app.name for app in APPS] == ["OpenCode", "Cline", "Continue", "Zed", "Claude Code", "Open WebUI", "Other"]
    html = page.get("/servers/").content.decode()
    assert all(f'<option value="{app.key}">{app.name}</option>' in html for app in APPS)


@pytest.mark.ac("MLX-203:AC3")
@pytest.mark.parametrize("name", ["old-name", "qwen-code"])
@pytest.mark.parametrize("app", APPS, ids=lambda app: app.key)
def test_the_settings_have_the_address_the_name_and_the_place(page, server, settings, app, name) -> None:
    settings.NADIR_GATEWAY_PORT = 12000
    html = ask(page, server, app=app.key, name=name)
    assert "http://127.0.0.1:12000" in html
    assert name in html
    assert app.where in html
    assert "Secret rules" not in html


@pytest.mark.ac("MLX-203:AC3")
def test_the_files_can_be_read_by_the_apps() -> None:
    model = json.loads(APP["opencode"].settings(example()))["providers"]["nadir"]["models"]["qwen-code"]
    assert model["capabilities"] == {"tools": True, "input": ["text", "image"], "output": ["text"]}
    assert model["limit"] == {"context": 262_144, "output": 8192}

    model = yaml.safe_load(APP["continue"].settings(example()))["models"][0]
    assert model["apiBase"] == "http://127.0.0.1:11380/v1"
    assert model["capabilities"] == ["tool_use", "image_input"]
    assert model["defaultCompletionOptions"] == {"contextLength": 262_144, "maxTokens": 8192}

    env = json.loads(APP["claude-code"].settings(example()))["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:11380"
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "262144"


@pytest.mark.ac("MLX-203:AC3")
def test_nothing_is_invented_when_the_model_does_not_say() -> None:
    unknown = example(context=None, has_tools=False, sees_images=False)
    model = json.loads(APP["opencode"].settings(unknown))["providers"]["nadir"]["models"]["qwen-code"]
    assert model["capabilities"] == {"tools": False, "input": ["text"], "output": ["text"]}
    assert model["limit"] == {"output": 8192}
    model = yaml.safe_load(APP["continue"].settings(unknown))["models"][0]
    assert "capabilities" not in model
    assert model["defaultCompletionOptions"] == {"maxTokens": 8192}
    assert "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in APP["claude-code"].settings(unknown)
    assert "Context Window Size" not in dict(APP["cline"].settings(unknown))
    assert "Context size (tokens)" not in dict(APP["other"].settings(unknown))


@pytest.mark.ac("MLX-203:AC3")
def test_the_longest_answer_of_a_specialized_name_wins(page, server) -> None:
    assert '"output": 900' in ask(page, server, name="qwen-short")
    assert '"output": 8192' in ask(page, server, name="qwen-code")


# AC4, AC5: the address


@pytest.mark.ac("MLX-203:AC4")
def test_the_address_follows_the_place(network) -> None:
    assert address_for("mac") == "http://127.0.0.1:11380"
    assert address_for("docker") == "http://host.docker.internal:11380"
    assert address_for("network") == "http://studio.local:11380"
    assert address_for("network", "192.168.1.20") == "http://192.168.1.20:11380"
    assert address_for("network", "127.0.0.1") == "http://studio.local:11380"
    with pytest.raises(AddressError):
        address_for("moon")


@pytest.mark.ac("MLX-203:AC4")
def test_a_gateway_on_one_address_only(settings) -> None:
    settings.NADIR_GATEWAY_HOST = "192.168.1.20"
    assert address_for("mac") == "http://192.168.1.20:11380"


@pytest.mark.ac("MLX-203:AC4")
def test_the_gateway_answers_a_container_of_this_mac() -> None:
    assert "host.docker.internal" in gateway_allowed_hosts()


@pytest.mark.ac("MLX-203:AC4")
@pytest.mark.parametrize(("typed", "address"), [
    ("https://ai.example.com", "https://ai.example.com"),
    (" http://proxy.example.com:4000/ ", "http://proxy.example.com:4000"),
    ("https://example.com/nadir/v1/", "https://example.com/nadir"),
    ("http://[fd00::1]:8080/v1", "http://[fd00::1]:8080"),
])
def test_an_address_typed_by_hand(typed, address) -> None:
    assert address_for("typed", typed=typed) == address


@pytest.mark.ac("MLX-203:AC4")
@pytest.mark.parametrize("typed", [
    "", "ai.example.com", "ftp://example.com", "http://a b", "http://user:pass@example.com", "http://example.com:0",
    "http://example.com:70000", "http://example.com?key=1", 'http://example.com/"', "javascript:alert(1)",
])
def test_a_wrong_address_is_explained(page, server, typed) -> None:
    html = ask(page, server, place="typed", typed=typed)
    assert "Enter the whole address" in html
    assert "data-copy" not in html


@pytest.mark.ac("MLX-203:AC5")
def test_another_computer_leads_to_the_setting(page, server, settings) -> None:
    html = ask(page, server, place="network")
    assert "Nadir only answers this Mac for now" in html
    assert 'href="/settings/"' in html
    assert "data-copy" not in html
    assert settings.NADIR_GATEWAY_HOST == "127.0.0.1"


@pytest.mark.ac("MLX-203:AC4")
def test_the_window_offers_each_address_of_this_mac(page, server, network) -> None:
    html = ask(page, server, place="network", host="192.168.1.20")
    assert 'data-hosts="studio.local,192.168.1.20"' in html
    assert "http://192.168.1.20:11380/v1" in html
    assert "127.0.0.1" not in html


# AC6, AC7: the colleague and the key


@pytest.mark.ac("MLX-203:AC6")
@pytest.mark.ac("MLX-203:AC7")
@pytest.mark.parametrize("app", APPS, ids=lambda app: app.key)
def test_the_text_for_a_colleague_is_complete(page, server, network, app) -> None:
    html = ask(page, server, app=app.key, place="network")
    text = next(text for text in re.findall(r'data-copy="(Connect .*?)"><svg|data-copy="(Connect .*?)">', html, re.DOTALL))
    text = "".join(text)
    assert "Address: http://studio.local:11380" in text
    assert "Model name: qwen-code" in text
    assert app.where in text
    assert f"replace {KEY_PLACEHOLDER} with the key that you receive separately" in text
    assert KEY not in html


@pytest.mark.ac("MLX-203:AC6")
def test_the_address_of_this_mac_is_not_for_a_colleague(page, server) -> None:
    assert "Copy for a Colleague" not in ask(page, server)
    assert "Copy for a Colleague" in ask(page, server, place="typed", typed="https://ai.example.com")


@pytest.mark.ac("MLX-203:AC7")
@pytest.mark.parametrize("app", APPS, ids=lambda app: app.key)
def test_the_key_is_replaced_by_a_placeholder(page, server, app) -> None:
    html = ask(page, server, app=app.key)
    assert KEY not in html
    assert KEY not in page.get("/servers/").content.decode()
    assert KEY_PLACEHOLDER in html
    assert "“Key for your apps”" in html


@pytest.mark.ac("MLX-203:AC7")
def test_the_window_says_when_no_key_is_needed(page, server, monkeypatch, settings, tmp_path) -> None:
    monkeypatch.delenv("NADIR_GATEWAY_API_KEY")
    monkeypatch.setattr(app_connections, "is_configured", lambda name: False)
    html = ask(page, server)
    assert "Nadir needs no key" in html
    assert f'"apiKey": "{NO_KEY}"' in html
    assert "none is needed" in ask(page, server, place="typed", typed="https://ai.example.com")


# AC8: the warnings


@pytest.mark.ac("MLX-203:AC8")
@pytest.mark.parametrize("app", APPS, ids=lambda app: app.key)
def test_the_window_warns_and_does_not_block(page, server, monkeypatch, app) -> None:
    monkeypatch.setattr(app_connections, "can_use_tools", lambda name: False)
    monkeypatch.setattr(app_connections, "context_tokens", lambda instance: 31_999)
    html = ask(page, server, app=app.key)
    assert ("cannot use tools" in html) == (app.key in CODING_APPS)
    assert ("31,999 tokens at most" in html) == (app.key in CODING_APPS)
    assert "data-copy" in html


@pytest.mark.ac("MLX-203:AC8")
def test_no_warning_for_a_model_that_suits(page, server) -> None:
    assert "text-amber-700" not in ask(page, server)


@pytest.mark.ac("MLX-203:AC8")
@pytest.mark.parametrize(("lifecycle", "status", "words"), [
    ("on_demand", "STOPPED", "The first answer takes longer"),
    ("manual", "STOPPED", "This model is off"),
    ("on_demand", "FAILED", "This model is off"),
])
def test_a_model_that_does_not_run_is_said(page, server, lifecycle, status, words) -> None:
    server.status = status
    server.server_config["ops"] = {"lifecycle_mode": lifecycle}
    server.save()
    html = ask(page, server, app="open-webui")
    assert words in html
    assert "data-copy" in html


# AC10: the documentation


@pytest.mark.ac("MLX-203:AC10")
@pytest.mark.parametrize("app", APPS, ids=lambda app: app.key)
def test_the_documentation_gives_the_same_settings(app) -> None:
    recipes = RECIPES.read_text(encoding="utf-8")
    place = "host.docker.internal" if app.key == "open-webui" else "127.0.0.1"
    settings = app.settings(example(f"http://{place}:11380"))
    if isinstance(settings, str):
        assert settings in recipes
    else:
        assert "\n".join(f"| {label} | `{value}` |" for label, value in settings) in recipes
    assert re.search(rf"^\| {app.name} \| ", recipes, re.MULTILINE)


@pytest.mark.ticket("MLX-214")
@pytest.mark.ac("MLX-214:AC3")
def test_an_app_that_nobody_tried_has_no_recipe() -> None:
    recipes = RECIPES.read_text(encoding="utf-8")
    assert "\n## Cursor\n" not in recipes
    assert "\n## Cursor / Claude — Nadir MCP" in recipes


@pytest.mark.ticket("MLX-214")
@pytest.mark.ac("MLX-214:AC1")
def test_zed_gets_what_the_model_can_do() -> None:
    def model(**values) -> dict:
        nadir = json.loads(APP["zed"].settings(example(**values)))["language_models"]["openai_compatible"]["Nadir"]
        assert nadir["api_url"] == "http://127.0.0.1:11380/v1"
        return nadir["available_models"][0]

    known = model()
    assert (known["name"], known["max_tokens"], known["max_output_tokens"]) == ("qwen-code", 262_144, 8192)
    assert known["capabilities"]["tools"] and known["capabilities"]["images"]
    unknown = model(context=None, has_tools=False, sees_images=False)
    assert unknown["max_tokens"] == 32_000, "Zed refuses a model without a size"
    assert not unknown["capabilities"]["tools"] and not unknown["capabilities"]["images"]
