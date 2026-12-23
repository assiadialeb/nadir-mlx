"""The Models page follows what changes outside of it (MLX-160)."""

from __future__ import annotations

import re

import pytest
from django.contrib.auth import get_user_model

from orchestrator import model_rows, views
from orchestrator.model_rows import list_state
from orchestrator.models import InferenceInstance, ModelDownload

pytestmark = [pytest.mark.ticket("MLX-160"), pytest.mark.django_db]


@pytest.fixture
def server() -> InferenceInstance:
    return InferenceInstance.objects.create(model_name="Chat-4B", port=11440, launch_mode="TEXT", status="RUNNING")


def test_the_state_changes_with_what_the_page_shows(server, monkeypatch) -> None:
    seen = [list_state()]
    assert list_state() == seen[0]

    def changed() -> bool:
        seen.append(list_state())
        return seen[-1] not in seen[:-1]

    server.status = "STOPPED"
    server.save()
    assert changed()
    server.server_config = {"ops": {"lifecycle_mode": "manual"}}
    server.save()
    assert changed()
    ModelDownload.objects.create(repo_id="maker/New", local_path="/x", status="DOWNLOADING")
    assert changed()
    monkeypatch.setattr(model_rows, "is_slot_lock_held_elsewhere", lambda port: True)
    assert changed()
    server.delete()
    assert changed()


def test_a_health_check_alone_does_not_update_the_page(server) -> None:
    before = list_state()
    InferenceInstance.objects.update(health_status="HEALTHY")
    assert list_state() == before


def test_the_page_starts_from_the_state_it_shows(server, client, monkeypatch) -> None:
    monkeypatch.setattr(views, "refresh_instance_health", lambda instance: None)
    client.force_login(get_user_model().objects.create_user("live-user"))
    html = client.get("/servers/").content.decode()
    state = re.search(r'data-state="(\w+)" data-state-url="([^"]+)"', html)
    assert client.get(state[2]).json() == {"state": state[1]}
    assert set(re.findall(r'data-live="(\w+)"', html)) == {"summary", "lists", "details"}
