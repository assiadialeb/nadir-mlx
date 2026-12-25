"""One loaded model under several names, each with its own instructions (MLX-185)."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import patch

import pytest

from orchestrator import lifecycle_services, skills
from orchestrator.gateway.route_cache import get_route_snapshot
from orchestrator.gateway.selectors import build_route_snapshot_from_db
from orchestrator.gateway.services.chat_request import with_instructions
from orchestrator.instance_changes import change_options, change_specialized
from orchestrator.models import InferenceInstance
from orchestrator.playground import chat_request, playground_models
from orchestrator.server_config_schema import parse_server_config_from_post, validate_and_normalize_server_config
from orchestrator.specialized_models import MOST, SpecializedModel, checked_specialized, find_specialized
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import MULTIMODAL, TEXT, gateway

pytestmark = pytest.mark.ticket("MLX-185")

RULES = "You only write Python."
CODE = {"name": "qwen-code", "system_prompt": RULES, "temperature": 0.2, "max_tokens": 900, "reasoning": "on"}
HELP = {"name": "qwen-help", "system_prompt": "You help customers."}
SPECIAL = SpecializedModel(**CODE)
QUESTION = [{"role": "user", "content": "Hi"}]


@pytest.fixture()
def server(db, settings, tmp_path) -> InferenceInstance:
    settings.MODELS_DIR = str(tmp_path)
    config = {"model_id": "qwen", "gateway_aliases": ["old-name"], "specialized": [CODE, HELP]}
    config = validate_and_normalize_server_config("TEXT", config, "Qwen")
    return InferenceInstance.objects.create(
        model_name="Qwen", port=11400, launch_mode="TEXT", status="RUNNING", server_config=config)


@pytest.fixture()
def engine(monkeypatch):
    engine = fake_engine.install(monkeypatch)
    engine.target = replace(TEXT, alias="qwen-code", special=SPECIAL)
    return engine


@pytest.fixture()
def page(client, django_user_model):
    client.force_login(django_user_model.objects.create_user("u"))
    return client


def save(page, server: InferenceInstance, items: object):
    return page.post(f"/models/{server.pk}/specialized/", json.dumps(items), content_type="application/json")


def names_of(server: InferenceInstance) -> list[str]:
    server.refresh_from_db()
    return [item["name"] for item in server.server_config.get("specialized", [])]


# AC1: add, edit, remove


@pytest.mark.ac("MLX-185:AC1")
def test_the_window_adds_edits_and_removes(page, server) -> None:
    url = f"/models/{server.pk}/specialized/"
    shown = page.get(url).json()
    assert (shown["items"], shown["reasoning"]) == ([CODE, HELP], ["off", "on"])
    edited = {"name": " qwen-help ", "system_prompt": "Be kind.", "temperature": "0.5", "max_tokens": "", "reasoning": ""}
    assert save(page, server, [edited, {"name": "new", "reasoning": "off"}]).status_code == 200
    assert page.get(url).json()["items"] == [
        {"name": "qwen-help", "system_prompt": "Be kind.", "temperature": 0.5}, {"name": "new", "reasoning": "off"},
    ]
    assert save(page, server, []).status_code == 200
    assert names_of(server) == []
    assert server.status == "RUNNING"  # Nothing restarts.


@pytest.mark.ac("MLX-185:AC1")
@pytest.mark.parametrize(
    ("items", "reason"),
    [
        ([{"name": "", "system_prompt": "x"}], "Give a name"),
        ([{"name": "two words", "system_prompt": "x"}], "may only contain"),
        ([{"name": "alone"}], "write its instructions"),
        ([{"name": "a", "temperature": 3}], "temperature must be a number"),
        ([{"name": "a", "temperature": "warm"}], "temperature must be a number"),
        ([{"name": "a", "max_tokens": 0}], "longest answer must be a number"),
        ([{"name": "a", "reasoning": "lots"}], "unknown reasoning"),
        ([{"name": "a", "system_prompt": "x" * 50_001}], "too long"),
        ([HELP, {**HELP, "name": "QWEN-HELP"}], "already used"),
        ([{**HELP, "name": "Qwen"}], "already used"),
        ([{**HELP, "name": "old-name"}], "already used"),
        ([{**HELP, "name": "taken"}], "already used"),
        ([{**HELP, "name": f"n{rank}"} for rank in range(MOST + 1)], "at most"),
        (["text"], "must be a list"),
        ({"name": "a"}, "must be a list"),
    ],
)
def test_a_wrong_list_is_refused_and_changes_nothing(page, server, items, reason) -> None:
    InferenceInstance.objects.create(
        model_name="Other", port=11401, launch_mode="TEXT", server_config={"model_id": "o", "specialized": [{"name": "taken"}]})
    answer = save(page, server, items)
    assert answer.status_code == 400
    assert reason in answer.json()["error"]
    assert names_of(server) == ["qwen-code", "qwen-help"]


@pytest.mark.ac("MLX-185:AC1")
def test_only_a_model_that_chats_and_a_readable_message(page, server) -> None:
    assert page.post(f"/models/{server.pk}/specialized/", "{", content_type="application/json").status_code == 400
    server.launch_mode = "IMAGE"
    with pytest.raises(ValueError, match="chats"):
        change_specialized(server, [HELP])


@pytest.mark.ac("MLX-185:AC1")
def test_an_account_is_needed(client, server) -> None:
    assert client.get(f"/models/{server.pk}/specialized/").status_code == 302


@pytest.mark.ac("MLX-185:AC1")
def test_the_options_keep_them(server) -> None:
    InferenceInstance.objects.filter(pk=server.pk).update(status="STOPPED")
    server.refresh_from_db()
    form = parse_server_config_from_post({"config_model_id": "qwen", "config_max_tokens": "77"}, "TEXT", "Qwen")
    change_options(server, port=None, launch_mode=None, server_config=form, restart=False)
    assert names_of(server) == ["qwen-code", "qwen-help"]
    assert server.server_config["max_tokens"] == 77
    # Another model cannot take one of these names, and this one keeps them apart.
    with pytest.raises(ValueError, match="already used"):
        change_options(server, port=None, launch_mode=None, server_config={**form, "model_id": "qwen-code"}, restart=False)


@pytest.mark.ac("MLX-185:AC1")
def test_a_model_that_no_longer_chats_loses_them() -> None:
    config = validate_and_normalize_server_config("EMBEDDING", {"specialized": [CODE]}, "Qwen")
    assert "specialized" not in config
    assert checked_specialized([], []) == []


# AC2, AC8: the lists


@pytest.mark.ac("MLX-185:AC2")
@pytest.mark.ac("MLX-185:AC8")
def test_the_apps_see_every_name_and_never_the_instructions(server, monkeypatch) -> None:
    get_route_snapshot(force_refresh=True)  # The gateway answers in another thread, without this database.
    monkeypatch.setattr(lifecycle_services, "maybe_speculative_wake", lambda _name: None)
    with gateway() as app:
        models = app.get("http://testserver/v1/models")
        tags = app.get("http://testserver/api/tags")
        shown = app.post("http://testserver/api/show", json={"model": "qwen-code"})
        one = app.get("http://testserver/v1/models/qwen-code")
    expected = ["qwen", "old-name", "qwen-code", "qwen-help"]
    assert [entry["id"] for entry in models.json()["data"]] == expected
    assert sorted(entry["name"].removesuffix(":latest") for entry in tags.json()["models"]) == sorted(expected)
    assert (shown.status_code, one.status_code) == (200, 200)
    assert all(RULES not in answer.text for answer in (models, tags, shown, one))


# AC3, AC8: one loaded model


@pytest.mark.ac("MLX-185:AC3")
@pytest.mark.ac("MLX-185:AC8")
def test_every_name_goes_to_the_same_server(server) -> None:
    targets = build_route_snapshot_from_db().running_targets
    assert {target.port for target in targets.values()} == {11400}
    assert targets["qwen-code"].special == SPECIAL
    assert targets["qwen"].special is None
    assert targets["old-name"].special is None
    assert RULES not in repr(targets["qwen-code"])  # A log could show a target.


@pytest.mark.ac("MLX-185:AC3")
@pytest.mark.ac("MLX-185:AC6")
@pytest.mark.parametrize("asleep", [False, True])
def test_the_name_survives_the_wake_up(server, asleep) -> None:
    ready = [False, True] if asleep else [True]
    with (
        patch.object(lifecycle_services, "_instance_is_ready", side_effect=[*ready, *[True] * 6]),
        patch.object(lifecycle_services, "start_instance"),
    ):
        target = lifecycle_services.ensure_instance_ready("QWEN-code")
    assert (target.alias, target.special) == ("qwen-code", SPECIAL)
    with patch.object(lifecycle_services, "_instance_is_ready", return_value=True):
        other = lifecycle_services.ensure_instance_ready("old-name")
    assert (other.alias, other.special) == ("qwen", None)  # As before.


# AC4, AC5, AC6: the four APIs


def ask(api: str, *, system: bool, stream: bool, **more) -> str:
    """The text of the answer, asked with the words of each API."""
    path, body = {
        "chat": ("/v1/chat/completions", {
            "messages": [*([{"role": "system", "content": "App"}] if system else []), *QUESTION]}),
        "responses": ("/v1/responses", {"input": "Hi", **({"instructions": "App"} if system else {})}),
        "anthropic": ("/v1/messages", {
            "max_tokens": 50, "messages": QUESTION, **({"system": "App"} if system else {})}),
        "ollama": ("/api/chat", {
            "messages": [*([{"role": "system", "content": "App"}] if system else []), *QUESTION]}),
    }[api]
    with gateway() as app:
        answer = app.post(f"http://testserver{path}", json={"model": "qwen-code", "stream": stream, **body, **more})
    assert answer.status_code == 200, answer.text
    return answer.text


APIS = ["chat", "responses", "anthropic", "ollama"]


@pytest.mark.ac("MLX-185:AC4")
@pytest.mark.ac("MLX-185:AC5")
@pytest.mark.ac("MLX-185:AC6")
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("system", [False, True])
@pytest.mark.parametrize("api", APIS)
def test_the_instructions_come_first_in_every_api(engine, api, system, stream) -> None:
    text = ask(api, system=system, stream=stream)
    first, second = engine.sent["messages"]
    content = first["content"]
    if isinstance(content, list):
        content = "".join(part["text"] for part in content)
    assert first["role"] in ("system", "developer")
    assert content == (f"{RULES}\n\nApp" if system else RULES)
    assert second["role"] == "user"
    assert '"qwen-code"' in text
    assert RULES not in text


@pytest.mark.ac("MLX-185:AC5")
@pytest.mark.parametrize("api", APIS)
def test_its_settings_apply_when_the_app_does_not_say(engine, api) -> None:
    ask(api, system=False, stream=False)
    assert engine.sent["temperature"] == 0.2
    assert engine.sent["max_tokens"] == (50 if api == "anthropic" else 900)  # Anthropic always says it.
    assert engine.sent["chat_template_kwargs"]["enable_thinking"] is True


@pytest.mark.ac("MLX-185:AC5")
@pytest.mark.parametrize(
    ("api", "said"),
    [
        ("chat", {"temperature": 0, "max_completion_tokens": 5, "reasoning_effort": "none"}),
        ("chat", {"temperature": 0, "max_tokens": 5, "chat_template_kwargs": {"enable_thinking": False}}),
        ("responses", {"temperature": 0, "max_output_tokens": 5, "reasoning": {"effort": "none"}}),
        ("anthropic", {"temperature": 0, "max_tokens": 5, "thinking": {"type": "disabled"}}),
        ("ollama", {"options": {"temperature": 0, "num_predict": 5}, "think": False}),
    ],
)
def test_the_app_wins_for_the_settings(engine, api, said) -> None:
    ask(api, system=False, stream=False, **said)
    sent = engine.sent
    assert sent["temperature"] == 0
    assert (sent.get("max_tokens") or sent.get("max_completion_tokens")) == 5
    assert 900 not in sent.values()
    assert sent["chat_template_kwargs"]["enable_thinking"] is False


@pytest.mark.ac("MLX-185:AC5")
def test_the_level_of_a_model_that_always_thinks(engine) -> None:
    engine.target = replace(
        MULTIMODAL, reasoning_levels=("low", "high", "max"), reasoning_level="max",
        special=SpecializedModel("quick", reasoning="low"))
    ask("chat", system=False, stream=False)
    assert engine.sent["reasoning_effort"] == "low"
    assert engine.sent["messages"] == QUESTION


@pytest.mark.ac("MLX-185:AC4")
def test_instructions_in_parts_and_a_request_without_messages() -> None:
    parts = [{"type": "text", "text": "App"}]
    merged = with_instructions([{"role": "system", "content": parts}], RULES)
    assert merged == [{"role": "system", "content": [{"type": "text", "text": f"{RULES}\n\n"}, *parts]}]
    assert with_instructions([{"role": "system", "content": None}], RULES)[0]["content"] == RULES
    assert with_instructions(None, RULES) is None


@pytest.mark.ac("MLX-185:AC5")
def test_the_old_text_route_says_where_to_go(engine) -> None:
    with gateway() as app:
        answer = app.post("http://testserver/v1/completions", json={"model": "qwen-code", "prompt": "Hi"})
    assert answer.status_code == 400
    assert "/v1/chat/completions" in answer.json()["error"]["message"]
    assert engine.requests == []


@pytest.mark.ac("MLX-185:AC5")
def test_the_count_of_tokens_includes_the_instructions(server, monkeypatch) -> None:
    # Only the original name says its other names (MLX-210).
    server.server_config.pop("gateway_aliases")
    server.save(update_fields=["server_config"])
    fake_engine.install(monkeypatch)
    get_route_snapshot(force_refresh=True)

    def count(name: str, **more) -> int:
        with gateway() as app:
            body = {"model": name, "messages": QUESTION, **more}
            return app.post("http://testserver/v1/messages/count_tokens", json=body).json()["input_tokens"]

    assert count("qwen-code") > count("qwen")
    assert count("qwen-code", system="App rules") > count("qwen", system="App rules")


@pytest.mark.ac("MLX-185:AC8")
def test_a_model_without_instructions_is_not_changed(engine) -> None:
    engine.target = TEXT
    ask("chat", system=True, stream=False)
    assert engine.sent["messages"] == [{"role": "system", "content": "App"}, *QUESTION]
    assert "temperature" not in engine.sent


# AC6: Activity


@pytest.mark.ac("MLX-185:AC6")
def test_activity_notes_the_name(engine) -> None:
    timing = "orchestrator.gateway.request_timing"
    with (
        patch(f"{timing}.telemetry_enabled", return_value=True),
        patch(f"{timing}.RequestTimingCollector.finalize", return_value=None),
        patch(f"{timing}.RequestTimingCollector.bind_target") as noted,
    ):
        ask("chat", system=False, stream=False)
    assert noted.call_args.kwargs["alias"] == "qwen-code"


# AC7: the Playground


@pytest.mark.ac("MLX-185:AC7")
def test_the_playground_offers_and_asks_each_name(page, server) -> None:
    keys = [str(server.pk), f"{server.pk}:qwen-code", f"{server.pk}:qwen-help"]
    assert [model["key"] for model in playground_models()] == keys
    html = page.get(f"/playground/?model={server.pk}").content.decode()
    assert f'value="{keys[1]}" data-mode="TEXT" data-name="qwen-code"' in html
    message = {"messages": [{"role": "user", "text": "Hi"}]}
    asked = chat_request({**message, "special": "qwen-code"}, server)
    assert asked["model"] == "qwen-code"
    assert "max_tokens" not in asked  # The specialized model has its own.
    assert chat_request({**message, "special": "qwen-code", "max_tokens": 10}, server)["max_tokens"] == 10
    assert chat_request({**message, "special": "qwen-help"}, server)["max_tokens"] == 2048
    assert chat_request({**message, "special": ""}, server)["model"] == "qwen"
    with pytest.raises(ValueError, match="no longer there"):
        chat_request({**message, "special": "gone"}, server)


@pytest.mark.ac("MLX-185:AC1")
def test_the_models_page_opens_the_window(page, server) -> None:
    html = page.get("/servers/").content.decode()
    assert f'data-specialized="/models/{server.pk}/specialized/"' in html
    assert "do not protect anything" in html
    assert find_specialized(server.server_config, "nothing") is None


# --- Skills (MLX-254) ---

SKILL = "Answer in one line only, without a greeting."


@pytest.fixture()
def skill(settings, tmp_path) -> skills.Skill:
    settings.NADIR_HOME = tmp_path / "nadir"
    kept = skills.new_skill({"name": "short", "description": "Short answers."}, SKILL)
    skills.save_skill(kept)
    return kept


def system_text(engine) -> str:
    content = engine.sent["messages"][0]["content"]
    return content if isinstance(content, str) else "".join(part["text"] for part in content)


@pytest.mark.ticket("MLX-254")
@pytest.mark.ac("MLX-254:AC1")
@pytest.mark.ac("MLX-254:AC3")
def test_skills_are_chosen_for_a_name(page, server, skill) -> None:
    shown = page.get(f"/models/{server.pk}/specialized/").json()
    assert [(item["name"], item["tokens"] > 5) for item in shown["skills"]] == [("short", True)]
    assert "context" in shown
    assert SKILL not in json.dumps(shown)
    items = [{"name": "brief", "skills": ["short", "short"]}, {**HELP, "skills": []}]
    assert save(page, server, items).json() == {}
    server.refresh_from_db()
    assert server.server_config["specialized"] == [{"name": "brief", "skills": ["short"]}, HELP]
    for wrong in ("short", ["../secret"], [3]):
        assert "list of names" in save(page, server, [{"name": "brief", "skills": wrong}]).json()["error"]


@pytest.mark.ticket("MLX-254")
@pytest.mark.ac("MLX-254:AC2")
@pytest.mark.ac("MLX-254:AC4")
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("api", APIS)
def test_the_skills_follow_the_instructions_in_every_api(engine, skill, api, stream) -> None:
    engine.target = replace(engine.target, special=replace(SPECIAL, skills=("short",)))
    text = ask(api, system=True, stream=stream)
    assert system_text(engine) == f"{RULES}\n\n# Skill: short\n\nShort answers.\n\n{SKILL}\n\nApp"
    assert SKILL not in text


@pytest.mark.ticket("MLX-254")
@pytest.mark.ac("MLX-254:AC5")
def test_a_change_of_a_skill_applies_to_the_next_request(engine, skill) -> None:
    engine.target = replace(engine.target, special=SpecializedModel("qwen-code", skills=("short", "gone")))
    for change, expected in (
        (replace(skill, instructions="Two lines."), "Two lines."),
        (replace(skill, is_on=False), None),
    ):
        skills.save_skill(change, replaces="short")
        ask("chat", system=False, stream=False)
        assert (expected in system_text(engine)) if expected else (engine.sent["messages"] == QUESTION)


@pytest.mark.ticket("MLX-254")
@pytest.mark.ac("MLX-254:AC5")
def test_the_page_of_the_skills_warns_when_a_model_uses_one(client, django_user_model, server, skill) -> None:
    client.force_login(django_user_model.objects.create_superuser("teacher"))
    assert "Used by" not in client.get("/skills/").content.decode()
    server.server_config["specialized"] = [{"name": "brief", "skills": ["short"]}]
    server.save(update_fields=["server_config"])
    assert 'data-confirm="Used by brief: your apps will get answers without it.' in client.get("/skills/").content.decode()
    form = {"replaces": "short", "name": "other", "description": "Short.", "instructions": SKILL}
    assert "Keep the name short: brief uses this skill." in client.post("/skills/save/", form).content.decode()
    client.post("/skills/short/switch/")
    assert "that now answer without it" in client.get("/skills/").content.decode()
