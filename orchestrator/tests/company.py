"""A small company for the tests of the gateway: its people, its models, and pretend engines (MLX-205)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from orchestrator import people
from orchestrator.gateway.app import create_app
from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.gateway_telemetry_services import flush_gateway_timing_writes
from orchestrator.models import InferenceInstance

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


class App(TestClient):
    """Waits for the late writes of each request: two threads cannot write in the database of the tests."""

    def request(self, *args: Any, **options: Any) -> httpx.Response:
        try:
            return super().request(*args, **options)
        finally:
            flush_gateway_timing_writes()


@pytest.fixture()
def app(monkeypatch, upstream, started) -> Iterator[TestClient]:
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", ADMIN)
    clear_gateway_route_cache()
    yield App(create_app(), raise_server_exceptions=False)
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
