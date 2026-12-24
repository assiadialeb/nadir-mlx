"""Who can use what on the gateway, route by route (MLX-205)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from orchestrator import image_assets, people
from orchestrator.batch_services import create_batch_file, create_batch_job, process_pending_batch_jobs
from orchestrator.gateway import auth
from orchestrator.gateway.app import create_app
from orchestrator.gateway.caller import Caller, current_caller
from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.gateway.router import GatewayTarget
from orchestrator.gateway_telemetry_services import flush_gateway_timing_writes
from orchestrator.models import GatewayBatchFile, GatewayBatchJob, InferenceInstance, PeopleGroup, Person

pytestmark = [pytest.mark.ticket("MLX-205"), pytest.mark.django_db(transaction=True)]

ADMIN = "only-the-administrator"
CHAT = [{"role": "user", "content": "Hi"}]
LINE = b'{"custom_id":"a","url":"/v1/chat/completions","body":{"model":"%s","messages":[]}}\n'
SOUND = {"file": ("a.wav", b"RIFF", "audio/wav")}
IMAGE = {"image": ("a.png", b"PNG", "image/png")}
# They say nothing of the models, of the people or of their work.
PUBLIC = {("GET", "/"), ("GET", "/api/version"), ("GET", "/health")} | {
    (method, path) for method in ("GET", "HEAD") for path in ("/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json")
}


def _json(**body: Any) -> Callable[[str], dict[str, Any]]:
    return lambda model: {"json": {"model": model, **body}}


def _form(files: dict[str, Any]) -> Callable[[str], dict[str, Any]]:
    return lambda model: {"data": {"model": model}, "files": files}


# Every route that uses a model: its kind of model, and a request for it.
MODEL_ROUTES: dict[str, tuple[str, Callable[[str], dict[str, Any]]]] = {
    "/v1/chat/completions": ("TEXT", _json(messages=CHAT)),
    "/v1/completions": ("TEXT", _json(prompt="Hi")),
    "/v1/responses": ("TEXT", _json(input="Hi")),
    "/v1/messages": ("TEXT", _json(messages=CHAT, max_tokens=9)),
    "/api/chat": ("TEXT", _json(messages=CHAT, stream=False)),
    "/api/generate": ("TEXT", _json(prompt="Hi", stream=False)),
    "/v1/embeddings": ("EMBEDDING", _json(input="Hi")),
    "/api/embed": ("EMBEDDING", _json(input="Hi")),
    "/api/embeddings": ("EMBEDDING", _json(prompt="Hi")),
    "/v1/rerank": ("RERANKER", _json(query="Hi", documents=["a"])),
    "/v1/images/generations": ("IMAGE", _json(prompt="A cat")),
    "/v1/images/edits": ("IMAGE", _form(IMAGE)),
    "/v1/images/variations": ("IMAGE", _form(IMAGE)),
    "/v1/audio/speech": ("TTS", _json(input="Hi")),
    "/v1/audio/transcriptions": ("STT", _form(SOUND)),
    "/v1/audio/transcriptions/stream": ("STT", _form(SOUND)),
    "/v1/audio/translations": ("STT", _form(SOUND)),
}
# The routes that only read the names of the models.
NAME_ROUTES = {("GET", "/v1/models/{model_id:path}"), ("POST", "/api/show")}
LIST_ROUTES = {("GET", "/v1/models"), ("GET", "/api/tags"), ("GET", "/api/ps")}
COUNT_ROUTE = ("POST", "/v1/messages/count_tokens")
OWNED_ROUTES = {
    ("POST", "/v1/files"), ("GET", "/v1/files"), ("GET", "/v1/files/{file_id}"), ("GET", "/v1/files/{file_id}/content"),
    ("DELETE", "/v1/files/{file_id}"), ("POST", "/v1/batches"), ("GET", "/v1/batches"), ("GET", "/v1/batches/{batch_id}"),
    ("POST", "/v1/batches/{batch_id}/cancel"), ("GET", "/v1/images/files/{file_id}"),
}


class Upstream:
    """Every engine at once. It notes what it received."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.answer: dict[str, Any] = {
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
            "data": [{"embedding": [0.1], "index": 0}], "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self._reply))

    def _reply(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json=self.answer)


@pytest.fixture()
def upstream(monkeypatch) -> Upstream:
    engine = Upstream()
    for module in ("http_proxy", "anthropic_proxy", "mode_proxy"):
        monkeypatch.setattr(f"orchestrator.gateway.services.{module}.get_http_client", engine.client)
    monkeypatch.setattr("orchestrator.lifecycle_services.probe_http_health", lambda _instance: True)
    return engine


@pytest.fixture()
def started(monkeypatch) -> list[str]:
    """The models that the gateway tried to start."""
    names: list[str] = []

    def start(name: str, *_args: Any, **_options: Any) -> None:
        names.append(name)
        raise RuntimeError("no engine in the tests")

    monkeypatch.setattr("orchestrator.lifecycle_services.start_instance", start)
    return names


@pytest.fixture()
def app(monkeypatch, upstream, started):
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", ADMIN)
    clear_gateway_route_cache()
    yield TestClient(create_app(), raise_server_exceptions=False)
    flush_gateway_timing_writes()
    clear_gateway_route_cache()


def model(name: str, mode: str = "TEXT", *, status: str = "RUNNING", **config: Any) -> InferenceInstance:
    port = 11400 + InferenceInstance.objects.count()
    row = InferenceInstance.objects.create(
        model_name=name, port=port, launch_mode=mode, status=status, server_config={"model_id": name, **config})
    clear_gateway_route_cache()
    return row


def person(name: str, *models: str) -> dict[str, str]:
    """A person of a group with these models. Gives the headers of their key."""
    group = people.add_group("boss", f"group of {name}", models)
    somebody = people.add_person("boss", name, is_app=False, groups=[group.pk], main_group=None)
    return {"Authorization": f"Bearer {people.add_key('boss', somebody, 'laptop')}"}


ALL = {"Authorization": f"Bearer {ADMIN}"}


def _all_routes(routes: list[Any]) -> list[Any]:
    """Those of the included routers too. FastAPI keeps them as they were written."""
    return [
        inner for route in routes
        for inner in (_all_routes(route.original_router.routes) if hasattr(route, "original_router") else [route])
    ]


@pytest.mark.ac("MLX-205:AC6")
def test_every_route_has_its_rule_here(app) -> None:
    """A new route fails here, until a test below says who can use it."""
    routes = {(method, route.path) for route in _all_routes(app.app.routes) for method in getattr(route, "methods", ["ANY"])}
    known = {("POST", path) for path in MODEL_ROUTES} | NAME_ROUTES | LIST_ROUTES | {COUNT_ROUTE} | OWNED_ROUTES | PUBLIC
    assert routes == known


@pytest.mark.ac("MLX-205:AC6")
def test_every_route_but_the_public_ones_refuses_an_unknown_key(app) -> None:
    assert image_assets.store_image_png(b"PNG")
    routes = [(method, path) for path in MODEL_ROUTES for method in ["POST"]] + sorted(NAME_ROUTES | LIST_ROUTES | {COUNT_ROUTE})
    routes += sorted(OWNED_ROUTES - {("GET", "/v1/images/files/{file_id}")})
    for headers in ({}, {"Authorization": "Bearer nadir-p-unknown"}, {"X-API-Key": "nadir-p-unknown"}):
        for method, path in routes:
            assert app.request(method, path, headers=headers).status_code == 401, (method, path)


@pytest.mark.ac("MLX-205:AC4")
@pytest.mark.ac("MLX-205:AC5")
@pytest.mark.ac("MLX-205:AC6")
@pytest.mark.parametrize("path", sorted(MODEL_ROUTES))
def test_a_model_that_is_not_allowed_answers_as_one_that_does_not_exist(app, upstream, started, path) -> None:
    mode, request = MODEL_ROUTES[path]
    model("mine", mode)
    model("theirs", mode)
    model("asleep", mode, status="STOPPED", ops={"lifecycle_mode": "on_demand"})
    key = person("Ana", "MINE")
    unknown = app.post(path, headers=key, **request("ghost1"))
    assert unknown.status_code == 404
    for name in ("theirs", "asleep", " Theirs "):
        refused = app.post(path, headers=key, **request(name))
        assert (refused.status_code, refused.text) == (404, unknown.text.replace("ghost1", name.strip()))
    assert upstream.requests == []
    assert started == []
    assert app.post(path, headers=key, **request("Mine")).status_code == 200
    assert app.post(path, headers=ALL, **request("theirs")).status_code == 200
    assert len(upstream.requests) == 2


@pytest.mark.ac("MLX-205:AC4")
@pytest.mark.ac("MLX-205:AC5")
def test_the_lists_show_only_the_models_of_the_key(app) -> None:
    model("qwen", specialized=[{"name": "support", "system_prompt": "Help."}, {"name": "legal", "system_prompt": "Law."}])
    model("voice", "TTS")
    key = person("Ana", "support", "voice")
    nobody = person("Bob")

    def names(headers: dict[str, str]) -> list[list[str]]:
        shown = [[row["id"] for row in app.get("/v1/models", headers=headers).json()["data"]]]
        shown += [[row["name"] for row in app.get(path, headers=headers).json()["models"]] for path in ("/api/tags", "/api/ps")]
        return [sorted(name.removesuffix(":latest") for name in row) for row in shown]

    assert names(key) == [["support", "voice"]] * 3
    assert names(nobody) == [[], [], []]
    assert names(ALL) == [["legal", "qwen", "support", "voice"]] * 3


@pytest.mark.ac("MLX-205:AC5")
def test_the_details_of_a_model_that_is_not_allowed(app, started) -> None:
    model("theirs", status="STOPPED", ops={"lifecycle_mode": "on_demand", "speculative_wake": True})
    key = person("Ana")
    for ask in (lambda name: app.get(f"/v1/models/{name}", headers=key), lambda name: app.post("/api/show", headers=key, json={"model": name})):
        refused, unknown = ask("theirs"), ask("ghost1")
        assert refused.status_code == unknown.status_code == 404
        assert refused.text == unknown.text.replace("ghost1", "theirs")
    assert started == []


@pytest.mark.ac("MLX-205:AC6")
def test_counting_tokens_does_not_reach_a_model_that_is_not_allowed(app, upstream) -> None:
    model("theirs", "MULTIMODAL", specialized=[{"name": "secret", "system_prompt": "Long instructions. " * 50}])
    key = person("Ana")

    def count(name: str, headers: dict[str, str]) -> int:
        return app.post("/v1/messages/count_tokens", headers=headers, json={"model": name, "messages": CHAT}).json()["input_tokens"]

    assert count("theirs", key) == count("secret", key) == count("ghost", key)
    assert upstream.requests == []
    assert count("secret", ALL) > count("ghost", ALL)


@pytest.mark.ac("MLX-205:AC3")
def test_a_change_applies_to_the_next_request(app) -> None:
    model("qwen")
    model("gemma")
    key, other = person("Ana", "qwen"), person("Bob", "qwen")
    ana, group = Person.objects.get(name="Ana"), PeopleGroup.objects.get(name="group of Ana")

    def ask(name: str = "qwen", headers: dict[str, str] = key) -> int:
        return app.post("/v1/chat/completions", headers=headers, json={"model": name, "messages": CHAT}).status_code

    second = {"X-API-Key": people.add_key("boss", ana, "phone")}
    assert (ask(), ask(headers=second), ask("gemma")) == (200, 200, 404)
    people.change_group("boss", group, group.name, ["gemma"])
    assert (ask(), ask("gemma")) == (404, 200)
    people.remove_key("boss", ana.keys.get(name="phone"))
    assert (ask("gemma"), ask("gemma", second)) == (200, 401)
    people.suspend_person("boss", ana, is_active=False)
    assert (ask("gemma"), ask(headers=other), ask(headers=ALL)) == (401, 200, 200)
    people.suspend_person("boss", ana, is_active=True)
    assert ask("gemma") == 200
    people.remove_person("boss", ana)
    assert (ask("gemma"), ask(headers=other)) == (401, 200)


@pytest.mark.ac("MLX-205:AC4")
def test_a_person_has_the_models_of_all_their_groups(app) -> None:
    model("qwen")
    model("gemma")
    key = person("Ana", "qwen")
    ana = Person.objects.get(name="Ana")
    more = people.add_group("boss", "more", ["gemma"])
    people.change_person("boss", ana, "Ana", is_app=False, groups=[more.pk, ana.main_group_id], main_group=None)
    assert [row["id"] for row in app.get("/v1/models", headers=key).json()["data"]] == ["gemma", "qwen"]
    people.change_person("boss", ana, "Ana", is_app=False, groups=[], main_group=None)
    assert app.get("/v1/models", headers=key).json()["data"] == []


@pytest.mark.ac("MLX-205:AC7")
def test_without_a_key_the_gateway_is_open_until_there_are_people(app, monkeypatch) -> None:
    monkeypatch.delenv("NADIR_GATEWAY_API_KEY")
    model("qwen")
    assert app.get("/v1/models").json()["data"][0]["id"] == "qwen"
    person("Ana", "qwen")
    monkeypatch.setattr("orchestrator.gateway.auth.people_exist", people.people_exist)
    assert app.get("/v1/models").status_code == 401


@pytest.mark.ac("MLX-205:AC10")
def test_the_keys_of_many_requests_are_read_together(app, monkeypatch) -> None:
    keys = [person(f"P{number}") for number in range(5)]
    readings: list[int] = []

    def read(asked: list[auth.SentKeys]) -> list[Caller | None]:
        readings.append(len(asked))
        return find_callers(asked)

    find_callers = auth.find_callers
    monkeypatch.setattr("orchestrator.gateway.auth.find_callers", read)

    async def ask(key: str) -> int | None:
        await auth.identify_caller(authorization=key, x_api_key=None, person=None)
        return current_caller().person_id

    async def all_at_once() -> list[Any]:
        sent = [keys[number % 5]["Authorization"] for number in range(99)] + ["Bearer nadir-p-unknown"]
        return await asyncio.gather(*(ask(key) for key in sent), return_exceptions=True)

    *found, refused = asyncio.run(all_at_once())
    ids = list(Person.objects.order_by("pk").values_list("pk", flat=True))
    assert found == [ids[number % 5] for number in range(99)]
    assert refused.status_code == 401
    assert sum(readings) == 100
    assert len(readings) <= 2


@pytest.mark.ac("MLX-205:AC6")
def test_a_database_that_fails_lets_nobody_in(app, monkeypatch, upstream) -> None:
    model("qwen")
    key = person("Ana", "qwen")

    def fail(_keys: Any) -> dict[str, Caller]:
        raise RuntimeError("down")

    monkeypatch.setattr("orchestrator.gateway.auth.callers_with_keys", fail)
    answer = app.post("/v1/chat/completions", headers=key, json={"model": "qwen", "messages": CHAT})
    assert (answer.status_code, answer.json()["error"]["code"]) == (500, "gateway_error")
    assert upstream.requests == []


# Files and overnight jobs


@pytest.fixture()
def two_people(app, batch_files_tmp) -> tuple[dict[str, str], dict[str, str]]:
    model("qwen")
    return person("Ana", "qwen"), person("Bob", "qwen")


def _send_file(app: TestClient, headers: dict[str, str], name: str = "qwen") -> str:
    sent = app.post("/v1/files", headers=headers, data={"purpose": "batch"}, files={"file": ("in.jsonl", LINE % name.encode())})
    return sent.json()["id"]


@pytest.mark.ac("MLX-205:AC6")
def test_each_one_sees_their_own_files_and_jobs(app, two_people) -> None:
    before = create_batch_file(purpose="batch", filename="old.jsonl", data=LINE % b"qwen")
    old_job = create_batch_job(input_file_id=before.file_id, endpoint="/v1/chat/completions")
    owners = {"ana": two_people[0], "bob": two_people[1], "admin": ALL}
    files = {name: _send_file(app, headers) for name, headers in owners.items()}
    job = {"endpoint": "/v1/chat/completions"}
    jobs = {
        name: app.post("/v1/batches", headers=headers, json={**job, "input_file_id": files[name]}).json()["id"]
        for name, headers in owners.items()
    }
    # What existed before the update is the administrator's.
    seen_files = {"ana": {files["ana"]}, "bob": {files["bob"]}, "admin": {files["admin"], before.file_id}}
    seen_jobs = {"ana": {jobs["ana"]}, "bob": {jobs["bob"]}, "admin": {jobs["admin"], old_job.batch_id}}
    for name, headers in owners.items():
        assert {row["id"] for row in app.get("/v1/files", headers=headers).json()["data"]} == seen_files[name]
        assert {row["id"] for row in app.get("/v1/batches", headers=headers).json()["data"]} == seen_jobs[name]
        for owner in owners:
            wanted = 200 if owner == name else 404
            for path in (f"/v1/files/{files[owner]}", f"/v1/files/{files[owner]}/content", f"/v1/batches/{jobs[owner]}"):
                assert app.get(path, headers=headers).status_code == wanted, (name, path)
            if owner != name:
                assert app.delete(f"/v1/files/{files[owner]}", headers=headers).status_code == 404
                assert app.post(f"/v1/batches/{jobs[owner]}/cancel", headers=headers).status_code == 404
                stolen = app.post("/v1/batches", headers=headers, json={**job, "input_file_id": files[owner]})
                assert stolen.status_code == 400
        assert app.post(f"/v1/batches/{jobs[name]}/cancel", headers=headers).json()["status"] == "cancelled"


def _run_jobs(app: TestClient, monkeypatch) -> None:
    def post(url: str, **request: Any) -> Any:
        request.pop("timeout")
        return app.post(httpx.URL(url).path, **request)

    monkeypatch.setattr("orchestrator.batch_services.httpx.post", post)
    monkeypatch.setattr("orchestrator.batch_services.batch_line_parallelism", lambda: 1)
    assert process_pending_batch_jobs() == 1


@pytest.mark.ac("MLX-205:AC6")
@pytest.mark.parametrize("change, answer", [("none", 200), ("models", 404), ("suspended", 401)])
def test_an_overnight_job_has_the_rights_of_its_person_when_it_runs(app, two_people, monkeypatch, change, answer) -> None:
    ana = Person.objects.get(name="Ana")
    file_id = _send_file(app, two_people[0])
    app.post("/v1/batches", headers=two_people[0], json={"endpoint": "/v1/chat/completions", "input_file_id": file_id})
    if change == "models":
        people.change_group("boss", ana.main_group, "sales", [])
    if change == "suspended":
        people.suspend_person("boss", ana, is_active=False)
    _run_jobs(app, monkeypatch)
    job = GatewayBatchJob.objects.get()
    side = job.output_file if answer == 200 else job.error_file
    assert side.person == ana
    people.suspend_person("boss", ana, is_active=True)
    line = json.loads(app.get(f"/v1/files/{side.file_id}/content", headers=two_people[0]).content)
    assert (line["error"] or {}).get("code") == {200: None, 404: "model_not_found", 401: "invalid_api_key"}[answer]


@pytest.mark.ac("MLX-205:AC6")
def test_only_the_administrator_can_speak_for_somebody(app, two_people) -> None:
    model("gemma")
    bob = str(Person.objects.get(name="Bob").pk)
    people.change_group("boss", PeopleGroup.objects.get(name="group of Bob"), "bobs", ["gemma"])

    def names(headers: dict[str, str]) -> list[str]:
        return [row["id"] for row in app.get("/v1/models", headers=headers).json()["data"]]

    assert names({**two_people[0], "X-Nadir-Person": bob}) == ["qwen"]
    assert names({**ALL, "X-Nadir-Person": bob}) == ["gemma"]
    assert app.get("/v1/models", headers={"X-Nadir-Person": bob}).status_code == 401
    assert app.get("/v1/models", headers={**ALL, "X-Nadir-Person": "x"}).status_code == 401


@pytest.mark.ac("MLX-205:AC6")
def test_the_work_of_a_removed_person_goes_with_them(app, two_people, batch_files_tmp) -> None:
    ana = Person.objects.get(name="Ana")
    file_id = _send_file(app, two_people[0])
    kept = _send_file(app, two_people[1])
    app.post("/v1/batches", headers=two_people[0], json={"endpoint": "/v1/chat/completions", "input_file_id": file_id})
    people.remove_person("boss", ana)
    assert [row.file_id for row in GatewayBatchFile.objects.all()] == [kept]
    assert not GatewayBatchJob.objects.exists()
    assert len([path for path in (batch_files_tmp / "batch_files").iterdir() if path.is_file()]) == 1


@pytest.mark.ac("MLX-205:AC6")
def test_a_running_job_stops_when_its_person_is_removed(app, two_people, monkeypatch) -> None:
    file_id = _send_file(app, two_people[0])
    app.post("/v1/batches", headers=two_people[0], json={"endpoint": "/v1/chat/completions", "input_file_id": file_id})

    def remove_then_answer(*_args: Any, **_options: Any) -> dict[str, Any]:
        people.remove_person("boss", Person.objects.get(name="Ana"))
        return {"custom_id": "a", "response": {}}

    monkeypatch.setattr("orchestrator.batch_services._post_chat_completion", remove_then_answer)
    assert process_pending_batch_jobs() == 1
    assert not GatewayBatchJob.objects.exists()
    assert not GatewayBatchFile.objects.exists()


# Images


@pytest.mark.ac("MLX-205:AC6")
@pytest.mark.parametrize("path", ["/v1/images/generations", "/v1/images/edits", "/v1/images/variations"])
def test_an_image_of_a_person_opens_only_with_their_key(app, upstream, monkeypatch, tmp_path, path) -> None:
    monkeypatch.setenv("IMAGE_OUTPUT_DIR", str(tmp_path))
    model("flux", "IMAGE")
    ana, bob = person("Ana", "flux"), person("Bob", "flux")

    def make(headers: dict[str, str]) -> str:
        link = image_assets.build_public_image_url(image_assets.store_image_png(b"PNG"))
        upstream.answer = {"data": [{"url": link}]}
        made = app.post(path, headers=headers, **MODEL_ROUTES[path][1]("flux"))
        return httpx.URL(made.json()["data"][0]["url"]).path

    mine, administrators = make(ana), make(ALL)
    assert app.get(mine, headers=ana).content == b"PNG"
    unknown = app.get("/v1/images/files/" + "0" * 32)
    for headers in ({}, bob, ALL):
        refused = app.get(mine, headers=headers)
        assert (refused.status_code, refused.text) == (404, unknown.text)
    # As before the update: an <img> has no key.
    assert app.get(administrators).status_code == 200


@pytest.mark.ac("MLX-205:AC6")
def test_the_owner_of_an_image_is_forgotten_with_it(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("IMAGE_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(image_assets, "image_output_ttl_seconds", lambda: -10)
    file_id = image_assets.store_image_png(b"PNG")
    image_assets.record_image_owner([file_id, "../escape"], 3)
    assert image_assets.image_owner(file_id) == "3"
    assert image_assets.image_owner("../escape") == ""
    image_assets.purge_expired_image_assets()
    assert list(tmp_path.iterdir()) == []


# Keys


@pytest.mark.ac("MLX-205:AC2")
@pytest.mark.ac("MLX-205:AC8")
def test_a_key_is_never_in_the_logs_nor_in_the_database(app, caplog) -> None:
    from django.core import serializers
    from django.apps import apps

    caplog.set_level(logging.DEBUG)
    model("qwen")
    key = person("Ana", "qwen")["Authorization"].removeprefix("Bearer ")
    for headers in ({"Authorization": f"Bearer {key}"}, {"X-API-Key": key}, {"Authorization": f"Bearer {key}x"}):
        app.post("/v1/chat/completions", headers=headers, json={"model": "qwen", "messages": CHAT})
        app.post("/v1/chat/completions", headers=headers, json={"model": "ghost", "messages": CHAT})
    flush_gateway_timing_writes()
    assert key.startswith(people.KEY_START) and len(key) > 40
    assert key not in caplog.text
    everything = [row for table in apps.get_app_config("orchestrator").get_models() for row in table.objects.all()]
    assert key not in serializers.serialize("json", everything)


@pytest.mark.ac("MLX-205:AC8")
def test_the_assistant_tools_say_nothing_of_the_people(monkeypatch) -> None:
    from orchestrator.mcp import tools

    person("Ana-Secret")
    names = [name for name in dir(tools) if "person" in name.lower() or "people" in name.lower()]
    assert names == []


def test_a_route_that_forgets_to_check_can_use_no_model(app, upstream) -> None:
    """The caller is nobody until the key is read."""
    from orchestrator.gateway.services.http_proxy import resolve_target_from_model

    model("qwen")

    @app.app.get("/forgotten")
    async def forgotten() -> str:
        target: GatewayTarget = await resolve_target_from_model("qwen")
        return replace(target).alias

    assert app.get("/forgotten", headers=ALL).status_code == 404
