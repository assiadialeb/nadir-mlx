"""One address for the models of all the Macs (MLX-226)."""

from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace

import httpx
import pytest
from django.contrib.auth.models import User
from django.db import DatabaseError
from django.urls import reverse
from fastapi.testclient import TestClient

from orchestrator import people
from orchestrator.costs import names_to_price
from orchestrator.gateway.gpu_scheduler import set_request_priority
from orchestrator.gateway.http_client import get_http_client, shutdown_http_client
from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.gateway.router import GatewayRouteError
from orchestrator.gateway.selectors import engines_of
from orchestrator.gateway.upstream_concurrency import requests_in_progress, reset_upstream_coordinator_for_tests
from orchestrator.instance_changes import change_protection
from orchestrator.lifecycle_services import ensure_instance_ready
from orchestrator.macs import engine_door, engines, links, server
from orchestrator.macs import fleet as fleet_module
from orchestrator.macs.fleet import Fleet
from orchestrator.macs.identity import LinkError
from orchestrator.models import GroupModel, InferenceInstance, MacLink, PeopleGroup, UsageLine
from orchestrator.tests.company import ALL, CHAT, model, person

pytestmark = [pytest.mark.ticket("MLX-226"), pytest.mark.django_db(transaction=True)]

FACTS = {"files": "weights", "template": "chat", "real_names": ["Gemma"], "reads_images": True}


@pytest.fixture()
def mac():
    return MacLink.objects.create(role=MacLink.HELPER, name="Laptop", address="10.0.0.2", port=11382, certificate="x", is_here=True)


@pytest.fixture()
def administrator(client, monkeypatch):
    monkeypatch.setattr(links, "read_state", lambda _link: {"version": "1.0"})
    client.force_login(User.objects.create_superuser("root"))
    return client


def announce(mac, *found, status="RUNNING"):
    """``found``: a name, or a name with the settings of its model."""
    rows = []
    for number, item in enumerate(found, start=1):
        name, more = (item, {}) if isinstance(item, str) else item
        config = {"model_id": name, **{key: value for key, value in more.items() if key not in ("mode", "facts", "id")}}
        rows.append(engines.Engine(
            id=more.get("id", number), folder="gemma-files", mode=more.get("mode", "MULTIMODAL"), status=status, config=config,
            facts={**FACTS, **more.get("facts", {})},
        ))
    engines.keep_engines(mac, rows)
    engines.compare()
    clear_gateway_route_cache()


@pytest.fixture()
def same_files(monkeypatch):
    monkeypatch.setattr(engines, "fingerprints", lambda _row: ("weights", "chat"))


def goes_to(name):
    """The engines that the next request can use."""
    return [target.base_url for target in engines_of(int(ensure_instance_ready(name).helper.rpartition("/")[2]))]


def listed(app, headers=ALL):
    return {row["id"]: row["metadata"] for row in app.get("/v1/models", headers=headers).json()["data"]}


# --- What a helper says ---


@pytest.fixture()
def files(settings, tmp_path):
    settings.MODELS_DIR = tmp_path
    folder = tmp_path / "gemma"
    folder.mkdir()
    header = b'{"a":1}'
    (folder / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"weights")
    (folder / "config.json").write_text('{"model_type": "gemma4", "vision_config": {}}')
    (folder / "chat_template.jinja").write_text("{{ messages }}")
    return folder


@pytest.mark.ac("AC1")
def test_ac1_a_helper_announces_its_models(files, mac):
    model("gemma", "MULTIMODAL", status="STOPPED")
    announce(mac, "other")
    [mine] = engines.my_engines()
    assert (mine["folder"], mine["mode"], mine["status"], mine["config"]["model_id"]) == ("gemma", "MULTIMODAL", "STOPPED", "gemma")
    assert mine["facts"]["files"] and mine["facts"]["template"]
    assert engines.Engines.model_validate({"engines": [mine]}).engines[0].folder == "gemma"


@pytest.mark.ac("AC6")
@pytest.mark.parametrize("change, is_same", [
    (lambda folder: None, True),
    (lambda folder: (folder / "README.md").write_text("notes"), True),
    (lambda folder: (folder / "config.json").write_text('{"model_type": "gemma4", "vision_config": {"a": 1}}'), False),
    (lambda folder: (folder / "chat_template.jinja").write_text("other"), False),
    (lambda folder: (folder / "model.safetensors").write_bytes((7).to_bytes(8, "little") + b'{"b":1}weights'), False),
])
def test_ac6_the_fingerprint_follows_the_files(files, change, is_same):
    row = model("gemma", "MULTIMODAL")
    before = engines.fingerprints(row)
    change(files)
    assert (engines.fingerprints(row) == before) is is_same


@pytest.mark.parametrize("name", ["gone", "../outside"])
def test_a_model_without_files_is_like_no_other(settings, tmp_path, name):
    settings.MODELS_DIR = tmp_path
    rows = [InferenceInstance(pk=pk, model_name=name, launch_mode="TEXT", server_config={"model_id": "chat"}) for pk in (1, 2)]
    assert engines.fingerprints(rows[0]) == ("", "")
    assert engines._to_compare(rows[0])["files"] != engines._to_compare(rows[1])["files"]


@pytest.mark.parametrize("wrong", [
    {"config": {"model_id": "two words"}}, {"mode": "VIDEO"}, {"id": "a"}, {"config": {"model_id": "a", "gateway_aliases": 3}},
])
def test_an_announcement_that_cannot_be_read_is_refused(wrong):
    good = {"id": 1, "folder": "a", "mode": "TEXT", "status": "RUNNING", "config": {"model_id": "a"}, "facts": {}}
    assert engines.Engines.model_validate({"engines": [good]})
    with pytest.raises(ValueError):
        engines.Engines.model_validate({"engines": [{**good, **wrong}]})


# --- The common list ---


@pytest.mark.ac("AC1")
def test_ac1_the_list_has_every_model_once(app, mac, same_files):
    model("chat", "MULTIMODAL", status="STOPPED")
    announce(mac, "chat", ("search", {"mode": "EMBEDDING", "ops": {"lifecycle_mode": "on_demand"}}))
    names = [row["id"] for row in app.get("/v1/models", headers=ALL).json()["data"]]
    assert sorted(names) == ["chat", "search"]
    assert {name: row["nadir"]["status"] for name, row in listed(app).items()} == {"chat": "running", "search": "running"}
    MacLink.objects.update(is_here=False)
    clear_gateway_route_cache()
    assert {name: row["nadir"]["status"] for name, row in listed(app).items()} == {"chat": "stopped", "search": "stopped"}


@pytest.mark.ac("AC1")
def test_a_change_of_the_helper_is_followed(app, mac):
    announce(mac, "chat", "old")
    row = InferenceInstance.anywhere.get(elsewhere__id=1)
    announce(mac, "chat")
    announce(mac, ("new", {"id": 1}))
    assert list(listed(app)) == ["new"]
    assert row.pk not in InferenceInstance.objects.values_list("pk", flat=True)
    mac.delete()
    assert not InferenceInstance.anywhere.exists()


def test_nothing_is_written_when_nothing_changed(mac):
    announce(mac, "chat")
    [row] = InferenceInstance.anywhere.all()
    same = engines.Engine(id=1, folder=row.model_name, mode=row.launch_mode, status="RUNNING", config={"model_id": "chat"}, facts=FACTS)
    assert not engines.keep_engines(mac, [same])
    assert not engines.compare()


def test_this_mac_never_manages_the_models_of_another(mac):
    announce(mac, "chat")
    assert not InferenceInstance.objects.exists()
    assert not InferenceInstance.every.exists()
    assert InferenceInstance.named().count() == 1


# --- One name, one model ---


@pytest.mark.ac("AC6")
@pytest.mark.parametrize("theirs, reason", [
    ({"facts": {"files": "others"}}, "the same: files."),
    ({"facts": {"template": "other"}}, "conversation template"),
    ({"max_tokens": 10}, "max_tokens"),
    ({"advanced": {"temp": 0.5}}, "temp"),
])
def test_ac6_two_different_models_do_not_share_a_name(app, mac, same_files, theirs, reason, administrator):
    model("chat", "MULTIMODAL", status="STOPPED")
    announce(mac, ("chat", theirs))
    [row] = InferenceInstance.anywhere.filter(mac=mac)
    assert reason in row.problem and "this Mac" in row.problem
    assert listed(app)["chat"]["nadir"]["status"] == "stopped"
    with pytest.raises(GatewayRouteError):
        ensure_instance_ready("chat")
    page = administrator.get(reverse("macs")).content.decode()
    assert "is also a model of this Mac" in page and "Not used" in page


@pytest.mark.ac("AC6")
def test_ac6_settings_that_change_no_answer_can_differ(mac, same_files):
    local = model("chat", "MULTIMODAL", advanced={"decode_concurrency": 2, "draft_model": "small"}, ops={"lifecycle_mode": "manual"})
    announce(mac, ("chat", {"host": "0.0.0.0", "advanced": {"prompt_cache_size": 3}, "protection": ["secrets"]}))
    assert InferenceInstance.anywhere.get(mac=mac).same_as == local


@pytest.mark.ac("AC6")
def test_ac6_the_name_stays_with_the_first_helper(app, mac):
    second = MacLink.objects.create(role=MacLink.HELPER, name="Mini", address="10.0.0.3", port=11382, certificate="y", is_here=True)
    announce(mac, "chat")
    announce(second, ("chat", {"facts": {"files": "others"}}))
    assert "a model of Laptop" in InferenceInstance.anywhere.get(mac=second).problem
    announce(mac)
    assert InferenceInstance.anywhere.get(mac=second).problem == ""
    assert goes_to("chat") == ["https://10.0.0.3:11382/engines/1"]


# --- Where a request goes ---


@pytest.mark.ac("AC2")
@pytest.mark.parametrize("local, theirs, life", [
    ("STOPPED", "RUNNING", "on_demand"), ("STOPPED", "STOPPED", "manual"), ("FAILED", "RUNNING", "manual"),
])
def test_ac2_a_request_goes_to_the_mac_that_has_the_model_ready(mac, same_files, started, local, theirs, life):
    row = model("chat", "MULTIMODAL", status=local, ops={"lifecycle_mode": life})
    announce(mac, "other", "chat", status=theirs)
    assert goes_to("chat") == ["https://10.0.0.2:11382/engines/2"]
    assert ensure_instance_ready("chat").instance_id == row.pk
    assert started == []


@pytest.mark.ac("AC2")
def test_ac2_this_mac_answers_when_it_can(mac, same_files, upstream, started):
    model("ready", "MULTIMODAL")
    model("asleep", "MULTIMODAL", status="STOPPED", ops={"lifecycle_mode": "on_demand"})
    announce(mac, "ready", "asleep", status="STOPPED")
    assert ensure_instance_ready("ready").helper == ""
    with pytest.raises(GatewayRouteError):  # The test starts nothing.
        ensure_instance_ready("asleep")
    assert started == ["asleep"]


@pytest.mark.ac("AC2")
def test_ac2_a_mac_that_is_not_there_receives_nothing(app, mac):
    announce(mac, "chat")
    MacLink.objects.update(is_here=False)
    answer = app.post("/v1/chat/completions", headers=ALL, json={"model": "chat", "messages": CHAT})
    assert answer.status_code == 503
    assert "Laptop" not in answer.text and "gemma" not in answer.text


@pytest.mark.ac("AC4")
def test_ac4_the_groups_and_the_budgets_are_those_of_the_main_mac(app, mac, upstream, usage_lines):
    announce(mac, "chat", "secret")
    ana = person("Ana", "chat")
    assert list(listed(app, ana)) == ["chat"]
    body = {"messages": CHAT}
    assert app.post("/v1/chat/completions", headers=ana, json={**body, "model": "secret"}).status_code == 404
    assert upstream.requests == []
    answer = app.post("/v1/chat/completions", headers=ana, json={**body, "model": "chat"})
    assert answer.status_code == 200
    row = InferenceInstance.anywhere.get(elsewhere__id=1)
    assert str(upstream.requests[0].url) == f"https://macs/{row.pk}/v1/chat/completions"
    assert [line.model for line in usage_lines] == ["chat"]
    assert not requests_in_progress(InferenceInstance.anywhere.get(elsewhere__id=1).pk)


@pytest.mark.ac("AC4")
def test_ac4_a_new_name_is_closed_to_the_groups(mac, same_files):
    group = PeopleGroup.objects.create(name="Sales")
    GroupModel.objects.create(group=group, name="chat")
    announce(mac, "chat")
    assert not group.models.exists()
    people.change_group("boss", group, "Sales", ["chat"])
    announce(mac, "chat", "more")
    announce(mac, "chat", status="STOPPED")
    assert [row.name for row in group.models.all()] == ["chat"]


@pytest.mark.ac("AC4")
def test_ac4_the_rules_are_chosen_on_the_main_mac(mac, same_files):
    special = {"name": "helpdesk", "system_prompt": "Help."}
    announce(mac, ("chat", {"protection": ["secrets"], "specialized": [special], "summarize": True}))
    row = InferenceInstance.anywhere.get(mac=mac)
    change_protection(row, "", "personal", is_on=True)
    change_protection(row, "helpdesk", "words", is_on=True)
    announce(mac, ("chat", {"specialized": [special, {"name": "new", "system_prompt": "New."}]}))
    assert ensure_instance_ready("chat").rules == ("personal", "secrets")
    assert ensure_instance_ready("helpdesk").rules == ("words",)
    assert ensure_instance_ready("new").rules == ("personal", "secrets")
    assert not ensure_instance_ready("chat").summarizes


@pytest.mark.ac("AC4")
def test_ac4_the_rules_stay_when_the_main_mac_removes_its_model(mac, same_files):
    local = model("chat", "MULTIMODAL", protection=["personal"])
    announce(mac, "chat")
    group = PeopleGroup.objects.create(name="Sales")
    GroupModel.objects.create(group=group, name="chat")
    local.delete()
    engines.compare()
    assert ensure_instance_ready("chat").rules == ("personal",)
    assert group.models.exists()


def test_the_pages_know_the_names_of_the_helpers(mac, administrator):
    announce(mac, "chat", ("voice", {"mode": "TTS"}))
    assert people.model_names() == ["chat", "voice"]
    assert [row.name for row in names_to_price()] == ["chat", "voice"]
    row = InferenceInstance.anywhere.get(elsewhere__id=1)
    administrator.post(reverse("protection_switch", args=[row.pk]), {"rule": "secrets", "is_on": "true"})
    assert InferenceInstance.anywhere.get(pk=row.pk).server_config["protection"] == ["secrets"]
    assert "chat" in administrator.get(reverse("protection")).content.decode()


@pytest.mark.parametrize("status, life, said", [
    ("RUNNING", "manual", "Ready"), ("STOPPED", "on_demand", "Asleep"), ("STOPPED", "manual", "Stopped"), ("FAILED", "manual", "Failed"),
])
@pytest.mark.ac("AC1")
def test_ac1_the_page_shows_the_state_of_each_model(mac, administrator, status, life, said):
    announce(mac, ("chat", {"ops": {"lifecycle_mode": life}}), status=status)
    assert said in administrator.get(reverse("macs")).content.decode()
    MacLink.objects.update(is_here=False)
    assert "Its Mac does not answer" in administrator.get(reverse("macs")).content.decode()


@pytest.mark.ac("AC7")
def test_ac7_the_client_sees_neither_the_mac_nor_the_real_model(app, mac, upstream):
    announce(mac, ("assistant", {"advanced": {"enable_thinking": False}}))
    upstream.answer["model"] = "gemma-files"
    upstream.answer["choices"][0]["message"]["content"] = "I am Gemma."
    answer = app.post("/v1/chat/completions", headers=ALL, json={"model": "assistant", "messages": CHAT})
    everything = answer.text + str(answer.headers) + app.get("/v1/models", headers=ALL).text
    assert answer.json()["choices"][0]["message"]["content"] == "I am assistant."
    for hidden in ("Laptop", "10.0.0.2", "emma"):
        assert hidden not in everything
    assert "Name: assistant" in json.loads(upstream.requests[0].content)["messages"][0]["content"]


@pytest.mark.ac("AC3")
@pytest.mark.parametrize("wanted", ["url", "b64_json"])
def test_ac3_the_images_of_a_helper_stay_on_the_main_mac(app, mac, upstream, wanted):
    announce(mac, ("painter", {"mode": "IMAGE"}))
    upstream.answer = {"created": 1, "data": [{"b64_json": base64.b64encode(b"PNG").decode()}]}
    body = {"model": "painter", "prompt": "A cat", "response_format": wanted}
    [image] = app.post("/v1/images/generations", headers=ALL, json=body).json()["data"]
    assert json.loads(upstream.requests[0].content)["response_format"] == "b64_json"
    if wanted == "url":
        assert list(image) == ["url"]
        assert app.get(httpx.URL(image["url"]).path).content == b"PNG"
    form = {key: (None, value) for key, value in body.items()}
    edited = app.post("/v1/images/edits", headers=ALL, files={**form, "image": ("a.png", b"PNG", "image/png")})
    assert list(edited.json()["data"][0]) == [wanted]


def test_an_image_that_a_helper_cannot_make_is_an_error(app, mac, upstream, monkeypatch):
    announce(mac, ("painter", {"mode": "IMAGE"}))

    def fail(_request):
        raise httpx.ConnectError("off")

    monkeypatch.setattr(upstream, "_reply", fail)
    files = {"model": (None, "painter"), "image": ("a.png", b"PNG", "image/png")}
    assert app.post("/v1/images/edits", headers=ALL, files=files).status_code == 502
    assert app.post("/v1/images/generations", headers=ALL, json={"model": "painter", "prompt": "A cat"}).status_code == 502


# --- The road to a helper ---


@pytest.fixture()
def road(monkeypatch, mac):
    """A helper that answers ``road.state``, or fails with it."""
    road = SimpleNamespace(state={**links.about_me(), "engines": []}, requests=[], closed=0)

    class Road(httpx.MockTransport):
        def __init__(self, **options):
            assert options in ({"verify": "trust", "trust_env": False}, {"trust_env": False})
            super().__init__(answer)

        async def aclose(self):
            road.closed += 1

    def answer(request):
        road.requests.append(request)
        if isinstance(road.state, Exception):
            raise road.state
        return httpx.Response(200, json=road.state)

    monkeypatch.setattr(fleet_module, "_trust", lambda link: "trust")
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", Road)
    return road


async def in_thread(work):
    return await asyncio.to_thread(work)


@pytest.mark.anyio
@pytest.mark.ac("AC1")
async def test_ac1_the_state_of_a_helper_is_followed(road, mac):
    fleet = Fleet(here=None)
    engine = {"id": 7, "folder": "a", "mode": "TEXT", "status": "RUNNING", "config": {"model_id": "chat"}, "facts": FACTS}
    road.state["engines"] = [engine]
    await fleet.look()
    assert await in_thread(lambda: people.model_names()) == ["chat"]

    def is_here() -> bool:
        return MacLink.objects.get(pk=mac.pk).is_here

    good, road.state = road.state, httpx.ConnectError("off")
    await fleet.look()
    assert await in_thread(is_here)  # Once is not enough.
    await fleet.look()
    assert not await in_thread(is_here)
    for wrong in ({**good, "protocol": 99}, {**good, "engines": "none"}, []):
        road.state = wrong
        await fleet.look()
        assert not await in_thread(is_here)
    road.state = good
    await fleet.look()
    assert await in_thread(is_here)
    await in_thread(MacLink.objects.all().delete)
    await fleet.look()
    assert (fleet.helpers, road.closed) == ({}, 1)


@pytest.mark.anyio
async def test_a_helper_that_cannot_be_trusted_is_not_used(road, monkeypatch, caplog):
    def refuse(_link):
        raise LinkError("Its certificate cannot be read.")

    monkeypatch.setattr(fleet_module, "_trust", refuse)
    fleet = Fleet(here=None)
    await fleet.look()
    assert (fleet.helpers, road.requests) == ({}, [])
    assert "Laptop cannot be used" in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize("error, is_said", [(DatabaseError("busy"), False), (RuntimeError("odd"), True)])
async def test_the_gateway_goes_on_after_a_failure(monkeypatch, caplog, error, is_said):
    looks = []

    async def look(_fleet):
        looks.append(1)
        if len(looks) == 1:
            raise error
        raise asyncio.CancelledError

    monkeypatch.setattr(Fleet, "look", look)
    monkeypatch.setattr(fleet_module, "_LOOK_SECONDS", 0)
    with pytest.raises(asyncio.CancelledError):
        await Fleet().follow()
    assert len(looks) == 2
    assert ("could not be followed" in caplog.text) is is_said


@pytest.mark.anyio
@pytest.mark.ac("AC2")
async def test_the_keys_of_this_mac_do_not_travel(road, mac):
    engine = {"id": 7, "folder": "a", "mode": "EMBEDDING", "status": "RUNNING", "config": {"model_id": "search"}, "facts": FACTS}
    road.state["engines"] = [engine]
    await shutdown_http_client()
    client = get_http_client()
    try:
        with pytest.raises(httpx.ConnectError):
            await client.post("https://macs/9999/v1/embeddings", json={})
        await fleet_module.fleet.look()
        address = (await in_thread(lambda: ensure_instance_ready("search"))).helper
        set_request_priority("batch")
        await client.post(f"{address}/v1/embeddings", json={}, headers={"authorization": "Bearer mine"})
    finally:
        await shutdown_http_client()
    sent = road.requests[-1]
    assert str(sent.url) == "https://10.0.0.2:11382/engines/7/v1/embeddings"
    assert sent.headers["host"] == "10.0.0.2:11382"
    assert "authorization" not in sent.headers
    assert sent.headers["x-nadir-priority"] == "batch"
    assert sent.extensions["timeout"]["connect"] == 3
    assert fleet_module.fleet.helpers == {}


# --- What a helper accepts ---


@pytest.fixture()
def helper(upstream, monkeypatch):
    """The link of a helper, called by its main Mac."""
    monkeypatch.setattr(engine_door, "get_http_client", upstream.client)
    reset_upstream_coordinator_for_tests()
    link = MacLink.objects.create(role=MacLink.MAIN, name="Studio", address="10.0.0.1", port=11382, certificate="x")
    return TestClient(server.create_app(link.pk))


@pytest.mark.ac("AC3")
@pytest.mark.parametrize("mode, path", [
    (mode, path) for mode, paths in engine_door._PATHS.items() for path in sorted(paths) if "audio/tr" not in path
])
def test_ac3_a_helper_answers_every_kind_of_request(helper, upstream, mode, path):
    row = model("chat", mode)
    answer = helper.post(f"/engines/{row.pk}{path}", json={"model": "anything", "input": "Hi"})
    assert (answer.status_code, answer.json()) == (200, upstream.answer)
    [sent] = upstream.requests
    assert (sent.url.path, sent.url.port) == (path, row.port)
    assert json.loads(sent.content)["model"] in ("chat", "default_model")
    assert not requests_in_progress(row.pk)
    assert not UsageLine.objects.exists()
    row.refresh_from_db()
    assert row.last_used_at  # Its Mac must not put it to sleep.


@pytest.mark.ac("AC3")
def test_ac3_a_helper_writes_down_a_recording(helper, upstream):
    row = model("ear", "STT")
    files = {"file": ("a.wav", b"RIFF sound", "audio/wav")}
    assert helper.post(f"/engines/{row.pk}/v1/audio/transcriptions", data={"model": "x"}, files=files).status_code == 200
    assert b"RIFF sound" in upstream.requests[0].content


@pytest.mark.ac("AC2")
def test_ac2_a_helper_refuses_what_its_model_does_not_do(helper, upstream, mac):
    chat = model("chat")
    announce(mac, "elsewhere")
    other = InferenceInstance.anywhere.get(mac=mac)
    for number, path in [(chat.pk, "/v1/embeddings"), (chat.pk, "/health"), (chat.pk + 99, "/v1/chat/completions"), (other.pk, "/v1/chat/completions")]:
        assert helper.post(f"/engines/{number}{path}", json={}).status_code == 404
    assert upstream.requests == []


@pytest.mark.parametrize("path, body", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": place}}]}]})
    for place in ("/etc/hosts", "http://127.0.0.1/a.png", "https://photos.example/a.png", "http://a/v1/images/files/" + "a" * 32)
] + [
    ("/v1/chat/completions", {"draft_model": "someone/else"}),
    ("/v1/messages/count_tokens", {"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "/a"}}]}]}),
    ("/v1/chat/completions", ["not an object"]),
])
def test_a_helper_opens_no_place_for_its_main_mac(helper, upstream, path, body):
    row = model("chat", "MULTIMODAL")
    assert helper.post(f"/engines/{row.pk}{path}", json=body).status_code == 400
    assert helper.post(f"/engines/{row.pk}{path}", content=b"not json").status_code == 400
    assert upstream.requests == []


def test_a_helper_frees_its_engine_when_it_fails(helper, upstream, monkeypatch):
    row = model("chat")
    path = f"/engines/{row.pk}/v1/chat/completions"

    def fail(_request):
        raise error

    monkeypatch.setattr(upstream, "_reply", fail)
    error = httpx.ConnectError("off")
    assert helper.post(path, json={}).status_code == 502
    error = httpx.ReadTimeout("slow")
    assert helper.post(path, json={}).status_code == 504
    error = RuntimeError("odd")
    with pytest.raises(RuntimeError):
        helper.post(path, json={})
    assert not requests_in_progress(row.pk)


def test_a_model_that_sleeps_is_woken_by_its_mac(helper, started):
    row = model("chat", status="STOPPED", ops={"lifecycle_mode": "on_demand"})
    answer = helper.post(f"/engines/{row.pk}/v1/chat/completions", json={})
    assert (answer.status_code, answer.json()["error"]["code"]) == (503, "model_unavailable")
    assert started == ["chat"]
