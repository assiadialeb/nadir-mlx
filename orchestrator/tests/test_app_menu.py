"""Models in the menu bar of the desktop app (MLX-160)."""

from __future__ import annotations

import pytest
from django.test import Client

from orchestrator import app_menu_views
from orchestrator.instance_locks import InstanceSlotBusy
from orchestrator.models import InferenceInstance
from orchestrator.tests.test_app_access import CSRF, HASH, SECRET

pytestmark = [pytest.mark.ticket("MLX-160"), pytest.mark.django_db]

AUTH = {"HTTP_AUTHORIZATION": f"Bearer {SECRET}"}


@pytest.fixture(autouse=True)
def app_mode(settings, monkeypatch):
    settings.NADIR_APP_SECRET_SHA256 = HASH
    settings.NADIR_GATEWAY_HOST, settings.NADIR_GATEWAY_PORT = "127.0.0.1", 11380
    monkeypatch.setattr(app_menu_views, "refresh_instance_health", lambda instance: None)
    monkeypatch.setattr(app_menu_views, "list_installed_models", lambda: [])


@pytest.fixture
def calls(monkeypatch) -> list[tuple]:
    done: list[tuple] = []
    for name in ("restart_instance_in_background", "request_instance_stop", "change_lifecycle"):
        monkeypatch.setattr(app_menu_views, name, lambda instance, *rest, _name=name: done.append((_name, *rest)))
    return done


def _server(name: str = "Chat-4B", status: str = "RUNNING", lifecycle: str = "always_on", port: int = 11440):
    return InferenceInstance.objects.create(
        model_name=name, port=port, launch_mode="TEXT", status=status,
        server_config={"ops": {"lifecycle_mode": lifecycle}},
    )


def _switch(server: InferenceInstance, on: str):
    return Client().post(f"/app/menu/{server.pk}/", {"on": on}, **AUTH)


def test_the_menu_lists_the_models_that_run_first() -> None:
    _server("A-stopped", "STOPPED", "manual", 11441)
    _server("B-asleep", "STOPPED", "on_demand", 11442)
    _server("C-running", port=11443)
    content = Client().get("/app/menu/", **AUTH).json()

    assert content["address"] == "http://127.0.0.1:11380/v1"
    assert set(content["memory"]) == {"used_gb", "total_gb"}
    assert [(model["name"], model["detail"], model["is_on"]) for model in content["models"]] == [
        ("B-asleep", "Text, asleep", True),
        ("C-running", "Text, running", True),
        ("A-stopped", "Text, stopped", False),
    ]
    assert "no longer wakes up" in content["models"][0]["off_note"]


@pytest.mark.parametrize(("status", "lifecycle", "on", "expected"), [
    ("STOPPED", "manual", "1", [("restart_instance_in_background",)]),
    ("FAILED", "always_on", "1", [("restart_instance_in_background",)]),
    ("RUNNING", "always_on", "1", []),
    ("LOADING", "always_on", "1", []),
    ("RUNNING", "always_on", "0", [("request_instance_stop",)]),
    ("STOPPED", "on_demand", "0", [("change_lifecycle", "manual", "")]),
])
def test_a_switch_acts_like_the_one_of_the_models_page(status, lifecycle, on, expected, calls) -> None:
    assert _switch(_server(status=status, lifecycle=lifecycle), on).status_code == 200
    assert calls == expected


def test_the_reason_of_a_refusal_is_returned(monkeypatch) -> None:
    def busy(instance) -> None:
        raise InstanceSlotBusy(instance.port)
    monkeypatch.setattr(app_menu_views, "restart_instance_in_background", busy)
    response = _switch(_server(status="STOPPED"), "1")
    assert response.status_code == 409
    assert response.json()["error"]


@pytest.mark.parametrize("header", [{}, {"HTTP_AUTHORIZATION": "Bearer wrong"}])
def test_only_the_app_sees_or_switches_the_models(header, calls) -> None:
    path = f"/app/menu/{_server().pk}/"
    assert Client().get("/app/menu/", **header).status_code == 403
    assert Client().post(path, {"on": "0"}, **header).status_code == 403
    assert Client().get("/app/menu/", REMOTE_ADDR="192.168.1.20", **AUTH).status_code == 404
    assert Client(enforce_csrf_checks=True).post(path, {"on": "0"}, **AUTH).status_code == 403
    assert calls == []


def test_the_requests_of_the_app_pass_the_form_protection(calls) -> None:
    client = Client(enforce_csrf_checks=True)
    client.cookies["csrftoken"] = CSRF
    path = f"/app/menu/{_server().pk}/"
    assert client.post(path, {"on": "0"}, HTTP_X_CSRFTOKEN=CSRF, **AUTH).status_code == 200
    assert calls == [("request_instance_stop",)]
