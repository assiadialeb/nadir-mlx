"""One model on several Macs: one line, and one group of settings (MLX-249)."""

from __future__ import annotations

import asyncio
import json

import pytest
from django.urls import reverse

from orchestrator.macs import copies, engines, orders
from orchestrator.macs.identity import LinkError
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.tests.company import model
from orchestrator.tests.test_macs_install import REPO, hub
from orchestrator.tests.test_macs_orders import asked, boss, done, helper, page_text, says

__all__ = ["boss", "done", "helper", "hub"]
pytestmark = [pytest.mark.ticket("MLX-249"), pytest.mark.django_db(transaction=True)]


@pytest.fixture()
def pair(two_macs, monkeypatch):
    """``chat`` on this Mac and on a laptop that lets it manage its models."""
    monkeypatch.setattr("orchestrator.views.refresh_instance_health", lambda _row: "UP")
    MacLink.objects.update(may_manage=True)
    return two_macs


def there():
    return InferenceInstance.anywhere.select_related("mac").get(mac__isnull=False)


def set_here(pair, **config):
    pair.here.server_config = {**pair.here.server_config, **config}
    pair.here.save()
    engines.compare()


def announce(pair, *, mode="TEXT", status="RUNNING", files="weights", **config):
    """The laptop says that its model is like this now."""
    engines.keep_engines(pair.mac, [engines.Engine(
        id=7, folder="a", mode=mode, status=status, config={"model_id": "chat", "max_concurrent_upstream": 1, **config},
        facts={"files": files, "template": "chat", "places": 1},
    )])
    engines.compare()


def send(pair, *, times=2):
    """What the loop does: it sends, then it reads the answers."""
    async def turns():
        said = []
        for _ in range(times):
            said.append(await pair.fleet._share_settings())
            if pair.helper.telling:
                await asyncio.wait([pair.helper.telling])
        return said

    return asyncio.run(turns())


# --- The settings ---


@pytest.mark.ac("AC4")
def test_ac4_a_change_is_sent_once_and_what_depends_on_the_mac_stays(pair, monkeypatch):
    sent = says(monkeypatch)
    assert send(pair) == [False, False]
    assert sent == []  # Nothing changed.
    set_here(pair, temp=0.0, max_concurrent_upstream=8, advanced={"top_k": 5, "decode_concurrency": 9})
    assert there().problem  # Not used until it has them.
    assert send(pair) == [False, True]
    engines.compare()
    [(_, path, body)] = sent
    assert path == "/models/7/settings"
    assert (body["mode"], body["restart"]) == ("TEXT", True)
    assert (body["config"]["temp"], body["config"]["max_concurrent_upstream"]) == (0.0, 1)
    assert body["config"]["advanced"] == {"top_k": 5}
    assert not there().problem
    assert send(pair, times=3) == [False] * 3
    assert len(sent) == 1


@pytest.mark.ac("AC4")
def test_ac4_a_new_name_follows_and_the_sleep_needs_no_restart(pair, monkeypatch):
    sent = says(monkeypatch)
    set_here(pair, model_id="talk")
    assert there().elsewhere["copy_of"] == pair.here.pk
    send(pair)
    engines.compare()
    assert (there().server_config["model_id"], there().same_as_id) == ("talk", pair.here.pk)
    set_here(pair, ops={"lifecycle_mode": "on_demand"})
    send(pair)
    assert [body["restart"] for _, _, body in sent] == [True, False]


@pytest.mark.ac("AC4")
def test_ac4_the_helper_applies_the_sleep_while_the_model_works(helper):
    row = model("chat")
    path, sleeps = f"/models/{row.pk}/settings", {"ops": {"lifecycle_mode": "on_demand", "idle_minutes": 45}}
    assert helper.post(path, json=asked(temp=0.5, **sleeps)).status_code == 409
    assert helper.post(path, json=asked(**sleeps)).status_code == 200
    row.refresh_from_db()
    assert row.server_config["ops"]["idle_minutes"] == 45
    assert row.status == "RUNNING"


@pytest.mark.ac("AC5")
def test_ac5_a_mac_that_was_away_receives_them_later(pair, boss, monkeypatch):
    sent = says(monkeypatch)
    MacLink.objects.update(is_here=False)
    set_here(pair, temp=0.2)
    send(pair)
    assert sent == []
    assert there().problem
    assert "It receives the new settings when it comes back." in page_text(boss)
    MacLink.objects.update(is_here=True)
    send(pair)
    engines.compare()
    assert len(sent) == 1
    assert not there().problem


@pytest.mark.ac("AC5")
def test_ac5_no_answer_is_asked_again(pair, monkeypatch):
    def silent(*_):
        raise LinkError("Laptop does not answer.")

    monkeypatch.setattr(orders, "ask_settings", silent)
    set_here(pair, temp=0.2)
    assert send(pair) == [False, False]
    assert list(copies.waiting()) == [pair.mac.pk]


@pytest.mark.ac("AC7")
def test_ac7_a_refusal_is_shown_and_not_repeated(pair, boss, monkeypatch):
    sent = says(monkeypatch, 409, detail="Not enough memory.")
    set_here(pair, temp=0.2)
    send(pair, times=4)
    assert len(sent) == 1
    text = page_text(boss)
    assert "It did not take the settings. Laptop: Not enough memory." in text
    boss.post(reverse("macs_follow", args=[pair.there.pk]))
    send(pair)
    assert len(sent) == 2


@pytest.mark.ac("AC7")
def test_ac7_a_change_made_on_the_helper_is_not_overwritten(pair, boss, monkeypatch):
    sent = says(monkeypatch)
    announce(pair, temp=0.9)
    send(pair)
    assert sent == []
    text = page_text(boss)
    assert "Not used: its settings are not those of this model (temp)." in text
    assert "Running on 1 of 2" in text
    boss.post(reverse("macs_follow", args=[pair.there.pk]))
    send(pair)
    assert "temp" not in sent[0][2]["config"]


@pytest.mark.ac("AC7")
def test_ac7_nothing_is_sent_without_the_permission(pair, boss, monkeypatch):
    sent = says(monkeypatch)
    MacLink.objects.update(may_manage=False)
    set_here(pair, temp=0.2)
    send(pair)
    boss.post(reverse("macs_everywhere", args=[pair.here.pk, "delete"]))
    assert sent == []
    text = page_text(boss)
    assert "Let the main Mac manage my models" in text
    assert reverse("macs_order", args=[pair.there.pk, "stop"]) not in text


@pytest.mark.ac("AC4")
def test_ac4_the_own_options_of_a_mac_do_not_change_the_others(pair, boss, monkeypatch):
    sent = says(monkeypatch)
    boss.post(reverse("macs_model_settings", args=[pair.there.pk]), {
        "launch_mode": "EMBEDDING", "config_model_id": "other", "config_temp": "0.9", "config_max_concurrent_upstream": "3",
    })
    [(_, _, body)] = sent
    assert body["mode"] == "TEXT"
    assert (body["config"]["model_id"], body["config"]["max_concurrent_upstream"]) == ("chat", "3")
    assert "temp" not in {**body["config"], **body["config"].get("advanced", {})}


# --- The page ---


@pytest.mark.ac("AC1")
@pytest.mark.ac("AC3")
def test_ac1_one_line_with_the_macs_and_one_state(pair, boss):
    response = boss.get(reverse("servers"))
    [row] = [row for rows in (response.context["available"], response.context["off"]) for row in rows]
    assert [place["name"] for place in row["places"]] == ["This Mac", "Laptop"]
    text = " ".join(response.content.decode().split())
    assert "Running on 2 Macs" in text
    assert "Where it runs" in text
    for order in ("stop", "delete"):
        assert reverse("macs_order", args=[pair.there.pk, order]) in text
    announce(pair, status="STOPPED")
    assert "Running on 1 of 2" in page_text(boss)


@pytest.mark.ac("AC2")
def test_ac2_the_switch_acts_on_every_mac(pair, boss, done, monkeypatch):
    sent = says(monkeypatch)
    boss.post(reverse("macs_everywhere", args=[pair.here.pk, "stop"]))
    assert done == [("stop", pair.here.model_name)]
    assert sent == [("POST", "/models/7/stop")]
    says(monkeypatch, 409, detail="Not enough memory.")
    answer = boss.post(reverse("macs_everywhere", args=[pair.here.pk, "start"]), follow=True)
    assert "Laptop: Not enough memory." in answer.content.decode()


@pytest.mark.ac("AC2")
def test_ac2_only_an_administrator_can_use_it(pair, client, django_user_model, done, monkeypatch):
    sent = says(monkeypatch)
    client.force_login(django_user_model.objects.create_user("ana"))
    assert client.post(reverse("macs_everywhere", args=[pair.here.pk, "stop"])).status_code == 403
    assert client.post(reverse("macs_follow", args=[pair.there.pk])).status_code == 403
    assert (done, sent) == ([], [])


@pytest.mark.ac("AC3")
def test_ac3_the_files_of_this_mac_join_the_line_of_the_helper(pair, boss, monkeypatch, settings, tmp_path):
    settings.MODELS_DIR = str(tmp_path)
    folder = tmp_path / "a"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}))
    (folder / "model.safetensors").write_bytes(b"weights")
    pair.here.delete()
    announce(pair, temp=0.4)
    response = boss.get(reverse("servers"))
    [row] = [row for rows in (response.context["available"], response.context["off"]) for row in rows]
    here, laptop = row["places"]
    assert (here["name"], here["instance"], laptop["name"]) == ("This Mac", None, "Laptop")
    assert json.loads(here["settings"]) == {"model_id": "chat", "temp": 0.4}


@pytest.mark.ac("AC3")
def test_ac3_this_mac_takes_the_rules_and_the_specialized_names(pair):
    pair.here.delete()
    engines.compare()
    special = {"name": "legal", "system_prompt": "You know the law.", "protection": ["secrets"]}
    InferenceInstance.anywhere.update(server_config={"model_id": "chat", "protection": ["secrets"], "specialized": [special]})
    here = model("chat")
    engines.compare()
    here.refresh_from_db()
    assert here.server_config == {"model_id": "chat", "protection": ["secrets"], "specialized": [special]}
    here.server_config = {"model_id": "chat"}  # The user removes them: they do not come back.
    here.save()
    engines.compare()
    here.refresh_from_db()
    assert here.server_config == {"model_id": "chat"}


@pytest.mark.ac("AC3")
def test_ac3_a_new_mac_does_not_take_the_lead(pair):
    pair.here.delete()
    engines.compare()
    first = there()
    InferenceInstance.anywhere.filter(pk=first.pk).update(mac=MacLink.objects.create(
        role=MacLink.HELPER, name="Tower", address="10.0.0.3", port=11382, certificate="y", is_here=True))
    announce(pair)  # The laptop was linked first, and has the model now.
    first.refresh_from_db()
    assert not first.same_as_id
    assert InferenceInstance.anywhere.get(mac=pair.mac).same_as_id == first.pk


@pytest.mark.ac("AC8")
def test_ac8_two_different_models_keep_two_lines(pair, boss):
    announce(pair, files="others")
    response = boss.get(reverse("servers"))
    rows = [row for rows in (response.context["available"], response.context["off"]) for row in rows]
    assert [len(row["places"]) for row in rows] == [1, 1]
    assert "is also a model of this Mac" in response.content.decode()
    assert not there().elsewhere["copy_of"]


# --- A new Mac ---


@pytest.mark.ac("AC6")
def test_ac6_the_settings_travel_with_the_order_to_install(pair, monkeypatch):
    sent = says(monkeypatch)
    pair.here.model_name = "Zeta-8B-4bit"
    set_here(pair, temp=0.3, max_concurrent_upstream=8)
    orders.ask_install(pair.mac, REPO)
    assert sent == [("POST", "/downloads", {"repo_id": REPO, "mode": "TEXT", "config": {"model_id": "chat", "temp": 0.3}})]


@pytest.mark.ac("AC6")
def test_ac6_the_helper_adds_the_model_with_them(helper, hub):
    refused = helper.post("/downloads", json={"repo_id": REPO, "mode": "TEXT", "config": {"trust_remote_code": True}})
    assert refused.status_code == 409
    assert hub == []
    assert helper.post("/downloads", json={"repo_id": REPO, "mode": "TEXT", "config": {"model_id": "chat", "temp": 0.3}}).status_code == 200
    hub.pop()()
    config = InferenceInstance.objects.get().server_config
    assert (config["model_id"], config["advanced"]) == ("chat", {"temp": 0.3})
