"""The warmup and the deep check ask a question that the engine can answer (MLX-232)."""

import json
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import patch

import httpx
import pytest

from orchestrator.instance_health import evaluate_instance_health, probe_generation_health, why_no_answer
from orchestrator.instance_warmup import maybe_run_load_warmup
from orchestrator.models import InferenceInstance

pytestmark = [pytest.mark.ticket("MLX-232"), pytest.mark.django_db]

CANNOT_LOAD = {"detail": "Failed to load model: missing weights"}


class _StrictEngine(BaseHTTPRequestHandler):
    """Like mlx-vlm: it refuses a request without ``model``, and loads the model at the first good one."""

    def do_GET(self) -> None:
        self._reply(200, {"status": "healthy"})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "model" not in body:
            self._reply(422, {"detail": [{"loc": ["body", "model"], "msg": "Field required"}]})
            return
        self.server.asked.append((self.path, body["model"]))
        self._reply(self.server.status, self.server.answer)

    def _reply(self, status: int, answer: dict) -> None:
        content = json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *_args: object) -> None:
        """Keep the output of the tests clean."""


@pytest.fixture
def engine() -> Iterator[Callable[..., tuple[InferenceInstance, list]]]:
    servers = []

    def start(status: int = 200, answer: dict | None = None, launch_mode: str = "MULTIMODAL"):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _StrictEngine)
        server.status, server.answer, server.asked = status, answer or {}, []
        Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        servers.append(server)
        instance = InferenceInstance.objects.create(
            model_name="Vision-4bit", port=server.server_port, launch_mode=launch_mode, status="RUNNING", pid=123,
            server_config={"model_id": "acme-vision"})
        return instance, server.asked

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.mark.ac("MLX-232:AC1")
@pytest.mark.parametrize(("launch_mode", "path", "model"), [
    ("MULTIMODAL", "/v1/chat/completions", "acme-vision"),
    ("TEXT", "/v1/chat/completions", "default_model"),
    ("EMBEDDING", "/v1/embeddings", "acme-vision"),
    ("RERANKER", "/v1/rerank", "acme-vision"),
])
def test_the_probe_names_the_model_as_the_gateway_does(engine, launch_mode, path, model) -> None:
    instance, asked = engine(launch_mode=launch_mode)
    assert probe_generation_health(instance) is True
    assert asked == [(path, model)]


@pytest.mark.ac("MLX-232:AC1")
def test_the_warmup_reaches_the_model_and_counts_as_activity(engine) -> None:
    instance, asked = engine()
    assert maybe_run_load_warmup(instance) is not None
    assert asked == [("/v1/chat/completions", "acme-vision")]
    instance.refresh_from_db()
    assert instance.last_used_at is not None


@pytest.mark.ac("MLX-232:AC2")
def test_the_warmup_of_a_model_that_cannot_load_is_a_failure(engine, caplog) -> None:
    instance, _asked = engine(400, CANNOT_LOAD)
    assert maybe_run_load_warmup(instance) is not None
    assert "Warmup generation failed" in caplog.text
    assert "Failed to load model" in caplog.text
    instance.refresh_from_db()
    assert instance.last_used_at is None


@pytest.mark.ac("MLX-232:AC2")
@pytest.mark.parametrize(("status", "health"), [(200, "HEALTHY"), (400, "DEGRADED")])
def test_the_deep_check_sees_a_model_that_cannot_load(engine, monkeypatch, status, health) -> None:
    monkeypatch.setenv("NADIR_DEEP_INSTANCE_HEALTH", "1")
    instance, asked = engine(status, CANNOT_LOAD)
    with (
        patch("orchestrator.instance_health.is_instance_process", return_value=True),
        patch("orchestrator.instance_health._find_listener_pids", return_value=[123]),
        patch.dict("orchestrator.instance_health._last_generation_probe_at", {instance.id: float("-inf")}),
    ):
        assert evaluate_instance_health(instance) == health
    assert len(asked) == 1


@pytest.mark.ac("MLX-232:AC3")
@pytest.mark.parametrize(("status", "is_healthy"), [
    (200, True),
    (400, False),
    (401, False),
    (404, False),
    (422, False),
    (429, True),
    (500, False),
    (503, False),
])
def test_what_each_status_says_about_the_health(engine, status, is_healthy) -> None:
    instance, _asked = engine(status)
    assert probe_generation_health(instance) is is_healthy


@pytest.mark.ac("MLX-232:AC3")
def test_a_busy_model_is_healthy_but_not_warm(engine) -> None:
    instance, _asked = engine(429, {"detail": "Too many requests"})
    assert probe_generation_health(instance) is True
    maybe_run_load_warmup(instance)
    instance.refresh_from_db()
    assert instance.last_used_at is None


@pytest.mark.ac("MLX-232:AC4")
@pytest.mark.parametrize("status", [400, 401, 429, 503])
def test_a_replacement_needs_a_real_answer_and_says_why(engine, status) -> None:
    instance, asked = engine(status, CANNOT_LOAD)
    assert "Failed to load model" in why_no_answer(instance)
    assert asked == [("/v1/chat/completions", "acme-vision")]


def test_a_kind_that_cannot_be_asked_or_an_engine_that_is_gone(engine) -> None:
    voice, asked = engine(launch_mode="TTS")
    assert probe_generation_health(voice) is True
    assert asked == []
    with patch("orchestrator.instance_health.httpx.post", side_effect=httpx.ConnectError("gone")):
        voice.launch_mode = "MULTIMODAL"
        assert probe_generation_health(voice) is False
