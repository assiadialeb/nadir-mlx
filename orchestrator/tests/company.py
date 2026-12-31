"""A small company for the tests of the gateway: its people, its models, and pretend engines (MLX-205)."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from orchestrator import people
from orchestrator.gateway.app import create_app
from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.gateway.upstream_concurrency import reset_upstream_coordinator_for_tests
from orchestrator.gateway_telemetry_services import flush_gateway_timing_writes
from orchestrator.lifecycle_services import ensure_instance_ready
from orchestrator.macs import engines
from orchestrator.macs.fleet import Fleet, _Helper
from orchestrator.models import InferenceInstance, MacLink

ADMIN = "only-the-administrator"
CHAT = [{"role": "user", "content": "Hi"}]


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
def app(monkeypatch, upstream, started) -> Iterator[TestClient]:
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", ADMIN)
    clear_gateway_route_cache()
    yield TestClient(create_app(), raise_server_exceptions=False)
    flush_gateway_timing_writes()
    clear_gateway_route_cache()


def free_port() -> int:
    """The system gives another one each time: series of tests that run together do not take the same (MLX-303)."""
    with socket.create_server(("127.0.0.1", 0)) as door:
        return door.getsockname()[1]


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


@pytest.fixture()
def two_macs(monkeypatch, started) -> SimpleNamespace:
    """``chat`` on this Mac and on a helper. ``hold``: the answers wait for it. ``instead``: what a host does, by host."""
    monkeypatch.setattr(engines, "fingerprints", lambda _row: ("weights", "chat"))
    reset_upstream_coordinator_for_tests()
    monkeypatch.setattr("orchestrator.lifecycle_services.probe_http_health", lambda _row: True)
    here = model("chat", "TEXT", max_concurrent_upstream=1)
    mac = MacLink.objects.create(role=MacLink.HELPER, name="Laptop", address="10.0.0.2", port=11382, certificate="x", is_here=True)
    engines.keep_engines(mac, [engines.Engine(
        id=7, folder="a", mode="TEXT", status="RUNNING", config={"model_id": "chat", "max_concurrent_upstream": 1},
        facts={"files": "weights", "template": "chat", "places": 1},
    )])
    engines.compare()
    macs = SimpleNamespace(
        here=here, there=InferenceInstance.anywhere.get(mac=mac), mac=mac, sent=[], hold=None, status=200, instead={},
    )

    async def answer(request: httpx.Request) -> httpx.Response:
        macs.sent.append(request)
        if macs.hold:
            await macs.hold.wait()
        if instead := macs.instead.get(request.url.host):
            return await instead(request)
        return httpx.Response(macs.status, json={"choices": []})

    road = httpx.MockTransport(answer)
    macs.helper = _Helper(mac, road)
    macs.fleet = Fleet(here=road, helpers={"10.0.0.2:11382": macs.helper})
    macs.address = ensure_instance_ready("chat").helper
    return macs
