"""The check before each request does not load the certificates of the Mac (MLX-204)."""

import json
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import MagicMock, patch

import pytest

from orchestrator.instance_health import probe_generation_health, probe_http_health

pytestmark = pytest.mark.ticket("MLX-204")


class _Engine(BaseHTTPRequestHandler):
    """A real local server, so that httpx does all its work."""

    status = 200
    body: dict = {}

    def _answer(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        content = json.dumps(self.body).encode()
        self.send_response(self.status)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    do_GET = do_POST = _answer

    def log_message(self, *_args: object) -> None:
        """Keep the output of the tests clean."""


@pytest.fixture
def engine() -> Iterator[Callable[..., MagicMock]]:
    servers = []

    def start(status: int = 200, body: dict | None = None) -> MagicMock:
        handler = type("Engine", (_Engine,), {"status": status, "body": body or {}})
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        servers.append(server)
        return MagicMock(id=1, port=server.server_port, launch_mode="TEXT", server_config={})

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.mark.ac("MLX-204:AC1")
@pytest.mark.parametrize("probe", [probe_http_health, probe_generation_health])
def test_a_check_does_not_load_the_certificates(engine, probe) -> None:
    instance = engine()
    with patch("ssl.create_default_context") as load:
        assert probe(instance)
        assert probe(instance)
    load.assert_not_called()


@pytest.mark.ac("MLX-204:AC2")
@pytest.mark.parametrize(("status", "body", "is_ready"), [
    (200, {}, True),
    (404, {}, True),
    (200, {"preload_in_progress": True}, False),
    (500, {}, False),
])
def test_the_check_gives_the_same_results(engine, status, body, is_ready) -> None:
    assert probe_http_health(engine(status, body)) is is_ready


@pytest.mark.ac("MLX-204:AC2")
def test_a_model_that_is_gone_is_not_ready() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Engine)
    port = server.server_port
    server.server_close()
    assert probe_http_health(MagicMock(port=port, server_config={})) is False
