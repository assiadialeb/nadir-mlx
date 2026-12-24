"""A pretend engine for the tests of the gateway, asked by the official libraries (MLX-190)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable
from typing import Any

import httpx
from fastapi.testclient import TestClient

from orchestrator.gateway.app import create_app
from orchestrator.gateway.router import CHAT_COMPLETIONS_PATH, GatewayTarget

MULTIMODAL = GatewayTarget("demo", 1, "MULTIMODAL", "127.0.0.1", 11400, "demo", CHAT_COMPLETIONS_PATH)
TEXT = GatewayTarget("demo", 1, "TEXT", "127.0.0.1", 11400, "default_model", CHAT_COMPLETIONS_PATH)
USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


class _Pieces(httpx.AsyncByteStream):
    """An answer in pieces. It notes how many were read, and if the gateway left before the end."""

    def __init__(self, lines: list[bytes]) -> None:
        self.lines, self.read, self.closed = lines, 0, False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for line in self.lines:
            self.read += 1
            yield line

    async def aclose(self) -> None:
        self.closed = True


class FakeEngine:
    def __init__(self) -> None:
        self.target = MULTIMODAL
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.pieces: Iterable[str] = ("Hello",)
        self.deltas: list[dict[str, Any]] = []
        self.finish = "stop"
        self.message: dict[str, Any] = {}
        self.error: tuple[int, dict[str, Any]] | None = None
        self.counted: httpx.Response | None = None
        self.stream: _Pieces | None = None

    @property
    def sent(self) -> dict[str, Any]:
        """The last chat request that the engine received."""
        return self.requests[-1][1]

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self._answer))

    def _answer(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append((request.url.path, body))
        if request.url.path.endswith("/count_tokens"):
            return self.counted or httpx.Response(404, json={})
        if self.error is not None:
            return httpx.Response(self.error[0], json=self.error[1])
        if body.get("stream"):
            self.stream = _Pieces(list(self._lines(body)))
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=self.stream)
        message = {"role": "assistant", "content": "".join(self.pieces), **self.message}
        choice = {"index": 0, "message": message, "finish_reason": self.finish}
        return httpx.Response(200, json={
            "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "demo", "choices": [choice], "usage": USAGE,
        })

    def _lines(self, body: dict[str, Any]) -> Iterable[bytes]:
        deltas = [*self.deltas, *({"content": piece} for piece in self.pieces)]
        for delta, finish in [*((delta, None) for delta in deltas), ({}, self.finish)]:
            yield _data({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        if (body.get("stream_options") or {}).get("include_usage"):
            yield _data({"choices": [], "usage": USAGE})
        yield b"data: [DONE]\n\n"


def _data(payload: dict[str, Any]) -> bytes:
    head = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "demo"}
    return b"data: " + json.dumps({**head, **payload}).encode() + b"\n\n"


def install(monkeypatch: Any) -> FakeEngine:
    engine = FakeEngine()
    for module in ("services.http_proxy", "services.anthropic_proxy"):
        monkeypatch.setattr(f"orchestrator.gateway.{module}.get_http_client", engine.client)
    monkeypatch.setattr("orchestrator.lifecycle_services.ensure_instance_ready", lambda _model: engine.target)
    monkeypatch.setattr("orchestrator.lifecycle_services.touch_instance_last_used_at", lambda _id: None)
    return engine


def gateway() -> httpx.Client:
    """The gateway as a client of the official libraries: they refuse the test client itself."""
    app = TestClient(create_app(), raise_server_exceptions=False)

    def answer(request: httpx.Request) -> httpx.Response:
        response = app.request(request.method, str(request.url), content=request.read(), headers=dict(request.headers))
        return httpx.Response(response.status_code, headers={"content-type": response.headers["content-type"]}, content=response.content)

    return httpx.Client(transport=httpx.MockTransport(answer))
