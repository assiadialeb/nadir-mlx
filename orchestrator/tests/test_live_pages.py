"""Benchmarks, its history and Activity follow what happens elsewhere, and the log of a model (MLX-159)."""

from __future__ import annotations

import re

import pytest
from django.contrib.auth import get_user_model

from orchestrator import views

pytestmark = [pytest.mark.ticket("MLX-159"), pytest.mark.django_db]


@pytest.fixture
def get(client):
    client.force_login(get_user_model().objects.create_user("live-pages"))
    return lambda path, **options: client.get(path, **options)


@pytest.mark.parametrize(("path", "parts"), [
    ("/benchmark/", {"servers", "no-server", "speeds", "results"}),
    ("/benchmark/history/", {"results"}),
    ("/activity/", {"summary", "requests", "logs"}),
])
def test_the_lists_are_live(get, path, parts) -> None:
    html = get(path).content.decode()
    assert set(re.findall(r'data-live="([\w-]+)"', html)) == parts
    assert html.count("js/live.js") == 1


def test_live_parts_only_change_when_there_is_news(get) -> None:
    """A value that differs at each request, such as a form token, would replace the list all the time."""
    pages = [re.sub(r'name="csrfmiddlewaretoken" value="\w+"', "", get("/benchmark/").content.decode()) for _ in range(2)]
    assert pages[0] == pages[1]
    live = pages[0].split('data-live="results"')[1].split("</section>")[0]
    assert "csrf" not in live


@pytest.mark.parametrize("written", ["Log file not found.", "", " \n"])
def test_a_missing_log_is_explained(get, monkeypatch, written) -> None:
    monkeypatch.setattr(views, "get_instance_logs", lambda name, port: written)
    assert "The log is written when the model starts." in get("/logs/Chat-4B/11440/").content.decode()


def test_the_log_follows_the_file(get, monkeypatch) -> None:
    monkeypatch.setattr(views, "get_instance_logs", lambda name, port: "<ready>")
    page = get("/logs/Chat-4B/11440/").content.decode()
    assert "&lt;ready&gt;</pre>" in page
    assert "js/logs.js" in page
    answer = get("/logs/Chat-4B/11440/", headers={"x-requested-with": "XMLHttpRequest"})
    assert answer.json() == {"logs": "<ready>"}
