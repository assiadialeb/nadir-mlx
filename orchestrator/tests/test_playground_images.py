"""The Playground creates images (MLX-176)."""

from __future__ import annotations

import base64
import json
import logging
import struct
import threading
from contextlib import contextmanager
from unittest.mock import patch

import httpx
import pytest
from django.contrib.auth import get_user_model

from orchestrator import playground_images
from orchestrator.models import InferenceInstance

pytestmark = [pytest.mark.ticket("MLX-176"), pytest.mark.django_db]

KEY = "key-of-the-apps"
PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0\0\0\rIHDR" + struct.pack(">II", 1344, 768) + b"rest").decode()
MADE = httpx.Response(200, json={"created": 1, "data": [{"b64_json": PNG}]})


@pytest.fixture
def page(client, monkeypatch):
    monkeypatch.setattr(playground_images, "_BEAT_SECONDS", 0.01)
    client.force_login(get_user_model().objects.create_user("painter"))
    return client


def make_model(name="flux", mode="IMAGE", status="RUNNING", port=11400, lifecycle="always_on") -> InferenceInstance:
    return InferenceInstance.objects.create(
        model_name=name, port=port, launch_mode=mode, status=status,
        server_config={"model_id": f"{name}-alias", "ops": {"lifecycle_mode": lifecycle}},
    )


@contextmanager
def gateway(answer):
    """A gateway that gives this answer, or raises it, and keeps what it was asked."""
    asked: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        if isinstance(answer, Exception):
            raise answer
        return answer(request) if callable(answer) else answer

    real = httpx.Client
    with patch.object(httpx, "Client", lambda **options: real(transport=httpx.MockTransport(handle), **options)):
        yield asked


def ask(page, server, prompt="A red apple", **options) -> tuple[int, list[dict]]:
    response = page.post(
        "/playground/chat/", content_type="application/json",
        data={"model": server.pk, "prompt": prompt, **options},
    )
    if not response.streaming:
        return response.status_code, [response.json()]
    events = [json.loads(line) for line in b"".join(response.streaming_content).splitlines()]
    return response.status_code, [event for event in events if event]


@pytest.mark.ac("MLX-176:AC1")
def test_image_models_are_in_the_menu_by_kind(page) -> None:
    make_model("a-flux", status="STOPPED", lifecycle="on_demand")
    make_model("b-off", status="STOPPED", port=11401)
    make_model("z-chat", mode="TEXT", port=11402)
    html = page.get("/playground/").content.decode()
    menu = html[html.index('<select id="chat-model"'):html.index("</select>")]
    assert menu.index('<optgroup label="Text">') < menu.index("z-chat") < menu.index('<optgroup label="Images">')
    assert "a-flux (asleep)" in menu
    assert "b-off" not in menu


@pytest.mark.ac("MLX-176:AC8")
def test_the_page_tells_what_it_cannot_try(page) -> None:
    make_model()
    assert "Voice, Transcription, Search and Ranking models cannot be tried here yet." in page.get("/playground/").content.decode()


@pytest.mark.ac("MLX-176:AC2")
@pytest.mark.ac("MLX-176:AC6")
def test_an_image_comes_with_its_time_and_its_size(page) -> None:
    with gateway(MADE) as asked:
        _status, events = ask(page, make_model())
    assert asked[0].url.path == "/v1/images/generations"
    assert events[0]["image"] == f"data:image/png;base64,{PNG}"
    assert events[0]["done"].keys() == {"width", "height", "seconds"}
    assert (events[0]["done"]["width"], events[0]["done"]["height"]) == (1344, 768)


@pytest.mark.ac("MLX-176:AC3")
def test_the_size_and_the_quality_are_sent(page) -> None:
    model = make_model()
    with gateway(MADE) as asked:
        ask(page, model, size="1344x768", quality="fast")
        ask(page, model, size="")
    chosen, default = (json.loads(request.content) for request in asked)
    assert chosen == {
        "model": "flux-alias", "prompt": "A red apple", "quality": "fast", "size": "1344x768", "response_format": "b64_json",
    }
    assert "size" not in default
    assert default["quality"] == "balanced"


@pytest.mark.parametrize(("prompt", "options", "reason"), [
    (" ", {}, "Describe the image"),
    ("x" * 4001, {}, "too long"),
    ("x", {"size": "9999x9999"}, "unexpected"),
    ("x", {"quality": "x"}, "unexpected"),
])
def test_a_wrong_request_is_refused_before_the_model(page, prompt, options, reason) -> None:
    with gateway(MADE) as asked:
        status, events = ask(page, make_model(), prompt, **options)
    assert status == 400
    assert reason in events[0]["error"]
    assert asked == []


@pytest.mark.ac("MLX-176:AC4")
def test_the_page_can_stop_waiting_while_the_model_works(monkeypatch) -> None:
    monkeypatch.setattr(playground_images, "_BEAT_SECONDS", 0.01)
    finish = threading.Event()
    with gateway(lambda _request: finish.wait(20) and MADE):
        events = playground_images.make_image({})
        assert [next(events) for _ in range(3)] == [{}, {}, {}]
        events.close()  # What the server does once the page is gone: it does not wait for the image.
        assert not finish.is_set()
        finish.set()
        for thread in threading.enumerate():
            if thread.name == "playground-image":
                thread.join(5)


@pytest.mark.ac("MLX-176:AC7")
@pytest.mark.parametrize(("answer", "reason"), [
    (httpx.Response(504, json={"error": {"code": "gateway_timeout"}}), "smaller size"),
    (httpx.Response(503, json={"error": {"code": "model_unavailable"}}), "This model is off"),
    (httpx.Response(500, json={"detail": "Image generation failed."}), "Image generation failed."),
    (httpx.Response(200, json={"data": []}), "stopped before the end"),
    (httpx.Response(200, json={"data": [{"b64_json": "bm90IGFuIGltYWdlIGF0IGFsbCwgcmVhbGx5"}]}), "stopped before the end"),
    (httpx.ConnectError("refused"), "Restart it in Settings"),
    (httpx.ReadError("cut"), "stopped before the end"),
])
def test_an_error_is_told_in_plain_words(page, answer, reason) -> None:
    with gateway(answer):
        status, events = ask(page, make_model())
    assert status == 200
    assert len(events) == 1
    assert reason in events[0]["error"]


@pytest.mark.ac("MLX-176:AC9")
def test_the_key_stays_between_nadir_and_its_gateway(page, monkeypatch, caplog) -> None:
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", KEY)
    caplog.set_level(logging.DEBUG)
    with gateway(MADE) as asked:
        _status, events = ask(page, make_model(), "my secret apple")
    assert asked[0].headers["authorization"] == f"Bearer {KEY}"
    assert KEY not in json.dumps(events) + page.get("/playground/").content.decode() + caplog.text
    assert "my secret apple" not in caplog.text


@pytest.mark.ac("MLX-176:AC5")
def test_the_image_can_be_saved() -> None:
    """The Mac app offers to save every link of this kind."""
    source = (playground_images.__file__ or "").replace("playground_images.py", "static/orchestrator/js/playground.js")
    with open(source, encoding="utf-8") as script:
        assert "save.download = 'nadir-image.png'" in script.read()
