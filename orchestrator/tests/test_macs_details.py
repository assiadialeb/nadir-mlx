"""The complete details of a model that only another Mac has (MLX-250)."""

from __future__ import annotations

import json

import pytest
from django.urls import reverse

from orchestrator.gateway.selectors import build_route_snapshot_from_db
from orchestrator.macs import engines
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.playground import can_try, chat_request, playground_models
from orchestrator.playground_voice import speech_request
from orchestrator.skills import models_with, new_skill, save_skill, token_counter
from orchestrator.tests.company import model
from orchestrator.tests.test_macs_orders import boss, done, helper, managed, page_text, says

__all__ = ["boss", "done", "helper", "managed"]
pytestmark = [pytest.mark.ticket("MLX-250"), pytest.mark.django_db(transaction=True)]

SPECIAL = {"name": "legal", "system_prompt": "You know the law."}


def announce(managed, *, mode="TEXT", facts=None, **config):
    engines.keep_engines(managed.mac, [engines.Engine(
        id=7, folder="a", mode=mode, status="RUNNING", config={"model_id": "chat", **config},
        facts={"files": "weights", "template": "chat", **(facts or {})},
    )])
    engines.compare()
    managed.there.refresh_from_db()
    return managed.there


def change(boss, row, items):
    return boss.post(reverse("macs_specialized", args=[row.pk]), json.dumps(items), content_type="application/json")


# --- When not in use ---


@pytest.mark.ac("AC1")
def test_ac1_the_sleep_is_read_and_changed_from_here(managed, boss, monkeypatch):
    sent = says(monkeypatch)
    row = announce(managed, temp=0.5, ops={"lifecycle_mode": "on_demand", "idle_minutes": 20})
    text = page_text(boss)
    assert 'value="on_demand" checked>' in text
    assert 'max="1440" value="20"' in text
    boss.post(reverse("macs_lifecycle", args=[row.pk]), {"lifecycle_mode": "manual", "idle_minutes": "45"})
    [(_, path, body)] = sent
    assert path == "/models/7/settings"
    assert body["restart"] is False
    assert body["config"]["ops"] == {"lifecycle_mode": "manual", "idle_minutes": "45"}
    assert body["config"]["temp"] == 0.5
    says(monkeypatch, 409, detail="Unknown choice.")
    answer = boss.post(reverse("macs_lifecycle", args=[row.pk]), {"lifecycle_mode": "never"}, follow=True)
    assert "Laptop: Unknown choice." in answer.content.decode()


@pytest.mark.ac("AC1")
def test_ac1_without_the_permission_it_is_only_read(managed, boss):
    row = announce(managed, ops={"lifecycle_mode": "on_demand"})
    MacLink.objects.update(may_manage=False)
    text = page_text(boss)
    assert 'value="on_demand" checked disabled>' in text
    assert reverse("macs_specialized", args=[row.pk]) not in text
    assert reverse("macs_order", args=[row.pk, "check"]) not in text


# --- What it can do ---


@pytest.mark.ac("AC2")
def test_ac2_the_results_of_the_helper_are_shown(managed, boss, monkeypatch):
    before = boss.get(reverse("servers_state")).json()["state"]
    announce(managed, facts={"check": {"results": {"text": True, "tools": False}, "at": "2026-12-25T10:30:00Z"}})
    assert boss.get(reverse("servers_state")).json()["state"] != before
    text = page_text(boss)
    assert "What it can do" in text
    assert "Does not work" in text
    assert "Checked on Dec 25" in text
    sent = says(monkeypatch)
    boss.post(reverse("macs_order", args=[managed.there.pk, "check"]))
    assert sent == [("POST", "/models/7/check")]


@pytest.mark.ac("AC2")
def test_ac2_the_helper_announces_and_makes_the_check(helper, monkeypatch):
    row = model("chat")
    monkeypatch.setattr("orchestrator.model_check.check_key", lambda _row: "key")
    assert helper.get("/state").json()["engines"][0]["facts"]["check"] == {"results": {}, "at": None, "is_waiting": False}
    assert helper.post(f"/models/{row.pk}/check").status_code == 200
    assert helper.get("/state").json()["engines"][0]["facts"]["check"]["is_waiting"] is True
    InferenceInstance.objects.update(status="STOPPED")
    assert helper.post(f"/models/{row.pk}/check").status_code == 409


# --- The Playground ---


@pytest.mark.ac("AC3")
def test_ac3_the_playground_has_the_model(managed, boss):
    row = announce(managed, facts={"context": 4000, "uses_tools": True}, specialized=[SPECIAL])
    assert f"{reverse('playground')}?model={row.pk}" in page_text(boss)
    first, special = playground_models()
    assert (first["key"], first["limit"], first["can_use_tools"]) == (str(row.pk), 4000, True)
    assert special["name"] == "legal"
    assert boss.get(reverse("playground"), {"model": row.pk}).status_code == 200
    asked = chat_request({"messages": [{"role": "user", "content": "Hi"}]}, row)
    assert (asked["model"], asked["max_tokens"]) == ("chat", 1000)
    count, is_exact = token_counter(row)
    assert (count("a" * 40), is_exact) == (10, False)


@pytest.mark.ac("AC3")
def test_ac3_a_voice_of_the_helper(managed):
    row = announce(managed, mode="TTS", facts={"voices": [["aiden", "Aiden"]]})
    assert playground_models()[0]["voices"] == (("aiden", "Aiden"),)
    assert speech_request({"text": "Hello", "voice": "aiden"}, row)["voice"] == "aiden"
    row = announce(managed, mode="TTS", facts={"is_described": True})
    assert speech_request({"text": "Hello", "description": "A calm voice"}, row)["instructions"] == "A calm voice"


@pytest.mark.ac("AC3")
def test_ac3_not_when_its_mac_is_away(managed):
    assert can_try(managed.there)
    MacLink.objects.update(is_here=False)
    assert not can_try(managed.there)
    assert playground_models() == []


@pytest.mark.ac("AC3")
def test_ac3_a_model_off_here_and_on_there_can_be_tried(two_macs):
    InferenceInstance.objects.update(status="STOPPED")
    two_macs.here.refresh_from_db()
    assert can_try(two_macs.here)


@pytest.mark.ac("AC3")
def test_ac3_an_app_can_be_connected(managed, boss):
    row = announce(managed, facts={"context": 100_000, "uses_tools": True})
    form = {"server": row.pk, "name": "chat", "app": "opencode", "place": "mac"}
    page = boss.post(reverse("connect_app"), form)
    assert page.status_code == 200
    assert "cannot use tools" not in page.content.decode()


# --- The specialized models ---


@pytest.mark.ac("AC4")
def test_ac4_a_renamed_one_keeps_its_rules(managed, boss, monkeypatch):
    row = announce(managed, specialized=[SPECIAL])
    row.server_config["specialized"][0]["protection"] = ["secrets"]
    row.save()
    shown = boss.get(reverse("macs_specialized", args=[row.pk])).json()
    assert (shown["items"][0]["name"], shown["isElsewhere"]) == ("legal", True)
    sent = says(monkeypatch)
    item = {"name": "law", "system_prompt": "You know the law.", "was": "legal", "summarize": True}
    assert change(boss, row, [item]).json() == {}
    assert sent == [("POST", "/models/7/specialized", {
        "items": [{"name": "law", "system_prompt": "You know the law.", "was": "legal"}],
    })]
    row = announce(managed, specialized=[{**SPECIAL, "name": "law"}])
    assert row.server_config["specialized"][0]["protection"] == ["secrets"]


@pytest.mark.ticket("MLX-254")
@pytest.mark.ac("MLX-254:AC6")
def test_the_skills_of_a_model_of_another_mac_come_from_this_one(managed, boss, monkeypatch, settings, tmp_path):
    settings.NADIR_HOME = tmp_path / "nadir"
    save_skill(new_skill({"name": "short", "description": "Short."}, "One line."))
    row = announce(managed, specialized=[SPECIAL])
    assert [skill["name"] for skill in boss.get(reverse("macs_specialized", args=[row.pk])).json()["skills"]] == ["short"]
    sent = says(monkeypatch)
    item = {"name": "legal", "skills": ["short"]}
    assert change(boss, row, [item]).json() == {}
    assert sent[0][2] == {"items": [item]}
    row = announce(managed, specialized=[item])
    target = build_route_snapshot_from_db().running_targets["legal"]
    assert target.helper
    assert target.special.instructions.endswith("One line.")
    assert models_with("short") == ["legal"]


@pytest.mark.ticket("MLX-255")
@pytest.mark.ac("MLX-255:AC1")
def test_a_mac_never_chooses_the_tools_of_another_one(managed, boss, monkeypatch):
    """They act with its accounts."""
    row = announce(managed, specialized=[SPECIAL])
    sent = says(monkeypatch)
    item = {**SPECIAL, "name": "law", "was": "legal", "servers": ["notes"], "can_change": True}
    assert change(boss, row, [item]).json() == {}
    assert sent[0][2] == {"items": [{**SPECIAL, "name": "law", "was": "legal"}]}
    # What its Mac announces changes nothing here.
    row = announce(managed, specialized=[{**SPECIAL, "name": "law", "servers": ["files"]}, {"name": "new", "servers": ["notes"]}])
    law, new = row.server_config["specialized"]
    assert (law["servers"], law["can_change"]) == (["notes"], True)
    assert "servers" not in new
    assert change(boss, row, [{**SPECIAL, "name": "law"}]).json() == {}
    row = announce(managed, specialized=[{**SPECIAL, "name": "law"}])
    assert "servers" not in row.server_config["specialized"][0]


@pytest.mark.ac("AC4")
def test_ac4_a_mistake_or_a_refusal_is_said(managed, boss, client, django_user_model, monkeypatch):
    row = announce(managed)
    model("mine")
    sent = says(monkeypatch)
    assert "write its instructions" in change(boss, row, [{"name": "law"}]).json()["error"]
    assert "already used" in change(boss, row, [{**SPECIAL, "name": "mine"}]).json()["error"]
    assert change(boss, row, "legal").status_code == 400
    assert boss.post(reverse("macs_specialized", args=[row.pk]), "{", content_type="application/json").status_code == 400
    assert sent == []
    says(monkeypatch, 409, detail="Busy.")
    assert change(boss, row, [SPECIAL]).json()["error"] == "Laptop: Busy."
    client.force_login(django_user_model.objects.create_user("ana"))
    assert client.get(reverse("macs_specialized", args=[row.pk])).status_code == 403


@pytest.mark.ac("AC4")
def test_ac4_the_helper_keeps_its_own_rules_and_summaries(helper):
    row = model("chat", specialized=[{**SPECIAL, "protection": ["secrets"], "summarize": True, "servers": ["notes"]}])
    path = f"/models/{row.pk}/specialized"
    items = [{**SPECIAL, "name": "law", "was": "legal"}, {"name": "new", "system_prompt": "New.", "summarize": True, "servers": ["notes"]}]
    assert helper.post(path, json={"items": items}).status_code == 200
    row.refresh_from_db()
    law, new = row.server_config["specialized"]
    assert (law["name"], law["protection"], law["summarize"]) == ("law", ["secrets"], True)
    assert law["servers"] == ["notes"]
    assert "servers" not in new
    assert "summarize" not in new
    assert helper.post(path, json={"items": [{"name": "empty"}]}).status_code == 409
    MacLink.objects.update(may_manage=False)
    assert helper.post(path, json={"items": []}).status_code == 403


@pytest.mark.ac("AC5")
def test_ac5_what_stays_there_is_said(managed, boss):
    assert "are on the page of Laptop." in page_text(boss)


# --- Two names that change places (MLX-259) ---


def _rules(row):
    return {item["name"]: (item.get("protection"), item.get("servers")) for item in row.server_config["specialized"]}


@pytest.fixture()
def swapped(managed, boss, monkeypatch):
    """The user gave each of two models the name of the other one. What the helper then announces."""
    legal, sales = SPECIAL, {"name": "sales", "system_prompt": "You sell."}
    row = announce(managed, specialized=[legal, sales])
    for item, rule, server in zip(row.server_config["specialized"], ("secrets", "personal"), ("notes", "files"), strict=True):
        item.update(protection=[rule], servers=[server])
    row.save()
    says(monkeypatch)
    asked = [{**legal, "name": "sales", "was": "legal", "servers": ["notes"]}, {**sales, "name": "legal", "was": "sales", "servers": ["files"]}]
    assert change(boss, row, asked).json() == {}
    return [{**legal, "name": "sales"}, {**sales, "name": "legal"}]


@pytest.mark.ticket("MLX-259")
@pytest.mark.ac("MLX-259:AC1")
@pytest.mark.ac("MLX-259:AC2")
def test_two_names_that_change_places_keep_their_rules_and_tools(managed, swapped):
    # Its Mac can still announce the names as they were before the change.
    announce(managed, specialized=[SPECIAL, {"name": "sales", "system_prompt": "You sell."}])
    for _ in range(2):
        row = announce(managed, specialized=swapped)
        assert "renamed" not in row.elsewhere
        assert _rules(row) == {"sales": (["secrets"], ["notes"]), "legal": (["personal"], ["files"])}


@pytest.mark.ticket("MLX-259")
@pytest.mark.ac("MLX-259:AC2")
def test_a_rule_changed_after_that_is_kept(managed, swapped):
    row = announce(managed, specialized=swapped)
    row.server_config["specialized"][0]["protection"] = ["secrets", "personal"]
    row.save()
    assert _rules(announce(managed, specialized=swapped))["sales"][0] == ["secrets", "personal"]


@pytest.mark.ticket("MLX-259")
@pytest.mark.ac("MLX-259:AC2")
def test_a_change_that_its_mac_refuses_changes_no_rule(managed, boss, monkeypatch):
    row = announce(managed, specialized=[SPECIAL])
    row.server_config["specialized"][0].update(protection=["secrets"], servers=["notes"])
    row.save()
    says(monkeypatch, 409, detail="Busy.")
    assert change(boss, row, [{**SPECIAL, "servers": ["files"]}]).json()["error"] == "Laptop: Busy."
    assert _rules(announce(managed, specialized=[SPECIAL])) == {"legal": (["secrets"], ["notes"])}
