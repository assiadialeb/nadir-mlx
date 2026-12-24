"""Measure each request for the monitoring tool of the user, whatever its route (MLX-201).

Only measures: no question, answer, instruction, content of a tool or name of a file. The texts, when the user chose
to send them, come cleaned from ``text_copy``. The names of the attributes are those of OpenTelemetry for language
models. They still change: they are here, and in ``text_copy`` for the texts.
"""

from __future__ import annotations

import logging
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from django.db import close_old_connections
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from orchestrator import monitoring, monitoring_sender
from orchestrator.gateway.metering import follow_usage
from orchestrator.gateway.request_timing import RequestTimingCollector, follow_request, stop_following
from orchestrator.models import UsageLine
from orchestrator.monitoring_names import Agreement
from orchestrator.monitoring_usage import usage_attributes
from orchestrator.otlp import Span, Value

logger = logging.getLogger(__name__)

TRACE_HEADER = "x-nadir-trace-id"
KIND = "gen_ai.operation.name"
PROVIDER = "gen_ai.provider.name"
MODEL = "gen_ai.request.model"
TOKENS_READ = "gen_ai.usage.input_tokens"
TOKENS_WRITTEN = "gen_ai.usage.output_tokens"
TOKENS_REUSED = "gen_ai.usage.cache_read.input_tokens"
FIRST_TOKEN_SECONDS = "gen_ai.response.time_to_first_chunk"
HTTP_STATUS = "http.response.status_code"
ERROR = "error.type"
# Langfuse has its own name for the first token: a date.
LANGFUSE_FIRST_TOKEN = "langfuse.observation.completion_start_time"

_CHAT, _TEXT, _EMBEDDINGS = "chat", "text_completion", "embeddings"
_IMAGE, _HEARING = "image_generation", "speech_to_text"
KINDS = {
    "/v1/chat/completions": _CHAT, "/v1/responses": _CHAT, "/v1/messages": _CHAT, "/api/chat": _CHAT,
    "/v1/completions": _TEXT, "/api/generate": _TEXT,
    "/v1/embeddings": _EMBEDDINGS, "/api/embed": _EMBEDDINGS, "/api/embeddings": _EMBEDDINGS,
    "/v1/rerank": "rerank",
    "/v1/images/generations": _IMAGE, "/v1/images/edits": _IMAGE, "/v1/images/variations": _IMAGE,
    "/v1/audio/speech": "text_to_speech",
    "/v1/audio/transcriptions": _HEARING, "/v1/audio/transcriptions/stream": _HEARING, "/v1/audio/translations": _HEARING,
}
_CANCELLED = "cancelled"
_NOT_ALLOWED = (401, 403)
# A request that a protection rule stopped: its texts stay here.
_STOPPED = ("protection_blocked", "protection_failed")


@dataclass
class Exchange:
    """A request and its answer, as the gateway sees them pass."""

    kind: str
    measures: RequestTimingCollector
    # What the Usage page counts for it. None when no tool wants to know who asked.
    lines: list[UsageLine] | None = None
    trace_id: bytes = field(default_factory=lambda: secrets.token_bytes(16))
    # The date for the tool, and a clock that never goes back for the durations.
    started_at: int = field(default_factory=time.time_ns)
    started: float = field(default_factory=time.perf_counter)
    seconds: float = 0
    status: int = 500
    is_complete: bool = False
    is_cancelled: bool = False

    def note_received(self, message: Message) -> None:
        if message["type"] == "http.disconnect" and not self.is_complete:
            self.is_cancelled = True

    def note_sent(self, message: Message) -> None:
        if message["type"] == "http.response.start":
            self.status = message["status"]
        elif message["type"] == "http.response.body" and not message.get("more_body", False):
            self.is_complete = True

    def close(self) -> None:
        self.seconds = time.perf_counter() - self.started

    @property
    def error(self) -> str:
        """The type of the error, never its message: it can hold a piece of the question."""
        if self.measures.error_code:
            return self.measures.error_code
        if self.status >= 400:
            return str(self.status)
        return _CANCELLED if self.is_cancelled else ""

    @property
    def agreements(self) -> tuple[Agreement, ...]:
        """For the texts of this request: one for each tool that receives them."""
        copy = self.measures.texts
        return copy.agreements if copy is not None else ()

    def _texts(self) -> dict[str, Value]:
        """The texts that can leave. Whatever goes wrong, only the measures do."""
        copy = self.measures.texts
        if copy is None or self.measures.error_code in _STOPPED or not any(agreement.is_given() for agreement in copy.agreements):
            return {}
        try:
            return dict(copy.attributes())
        except Exception as error:  # Its message could hold a piece of the text.
            logger.warning("The texts of a request are not sent to the monitoring tool (%s).", type(error).__name__)
            return {}

    def _usage(self) -> dict[str, Value]:
        """Who asked and what it costs. Whatever goes wrong, the measures still leave."""
        if not self.lines:
            return {}
        try:
            return usage_attributes(self.lines)
        except Exception:
            logger.exception("Who sent a request is not said to the monitoring tools")
            return {}
        finally:
            close_old_connections()

    def span(self) -> Span:
        measures = self.measures
        first = self._first_token_seconds()
        known: dict[str, Value | None] = {
            KIND: self.kind,
            PROVIDER: "nadir",
            MODEL: measures.asked or None,
            TOKENS_READ: measures.prompt_tokens,
            TOKENS_WRITTEN: measures.completion_tokens,
            TOKENS_REUSED: measures.cached_prompt_tokens,
            FIRST_TOKEN_SECONDS: first,
            LANGFUSE_FIRST_TOKEN: self._date(first) if first is not None else None,
            HTTP_STATUS: self.status,
            ERROR: self.error or None,
        }
        return Span(
            trace_id=self.trace_id,
            span_id=self.trace_id[:8],
            name=f"{self.kind} {measures.asked}".strip(),
            start=self.started_at,
            end=self.started_at + int(self.seconds * 1e9),
            attributes={name: value for name, value in known.items() if value is not None},
            texts=self._texts(),
            usage=self._usage(),
            error=self.error,
        )

    def _first_token_seconds(self) -> float | None:
        """Only for a streamed answer: in the others, everything comes at once."""
        first = self.measures.first_any_token_mono
        return max(0.0, first - self.started) if first is not None and self.measures.stream else None

    def _date(self, seconds: float) -> str:
        return (datetime.fromtimestamp(self.started_at / 1e9, timezone.utc) + timedelta(seconds=seconds)).isoformat()


class MonitoringMiddleware:
    """Follow the requests to the models. It does nothing while no tool is connected."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = KINDS.get(scope["path"]) if scope["type"] == "http" and scope["method"] == "POST" else None
        connections = monitoring.active_connections() if kind else ()
        if kind is None or not connections:
            await self.app(scope, receive, send)
            return
        lines = follow_usage() if any(connection.who for connection in connections) else None
        exchange = Exchange(kind, follow_request(), lines)

        async def note_and_receive() -> Message:
            message = await receive()
            exchange.note_received(message)
            return message

        async def note_and_send(message: Message) -> None:
            if message["type"] == "http.response.start" and message["status"] not in _NOT_ALLOWED:
                # So that the app can give the opinion of its user to the tool itself.
                named = (TRACE_HEADER.encode(), exchange.trace_id.hex().encode())
                message = {**message, "headers": [*message.get("headers", ()), named]}
            await send(message)
            exchange.note_sent(message)

        try:
            await self.app(scope, note_and_receive, note_and_send)
        finally:
            exchange.close()
            stop_following()
            if exchange.status not in _NOT_ALLOWED:
                monitoring_sender.add(connections, exchange.span, exchange.agreements)
