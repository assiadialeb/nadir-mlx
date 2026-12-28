"""Counts what one request used, where the gateway talks to the engine (MLX-206).

Every API ends there, so a request is counted once whatever its shape. A request that the gateway or the
engine refuses is never closed: it is not counted.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any

import httpx
from django.utils import timezone

from orchestrator import budgets, usage
from orchestrator.gateway.caller import current_caller
from orchestrator.gateway.protocol.chat_sse import ChatSseEvent
from orchestrator.gateway.protocol.token_estimate import estimate_chat_tokens, estimate_text_tokens
from orchestrator.gateway.router import GatewayTarget
from orchestrator.models import UsageLine
from orchestrator.stt_response_formats import AUDIO_SECONDS_HEADER

logger = logging.getLogger(__name__)

# The texts that a model reads, in the requests that are not a chat.
_TEXTS = ("prompt", "input", "query", "documents")
# They count words, not tokens.
_COUNTS_ARE_ESTIMATES = frozenset({"EMBEDDING"})


# The lines of the request in progress, for the monitoring tools (MLX-234). The tasks of a request share the list.
_followed: ContextVar[list[UsageLine] | None] = ContextVar("nadir_gateway_usage_lines", default=None)


def follow_usage() -> list[UsageLine]:
    """The list that receives the lines of the request that starts."""
    lines: list[UsageLine] = []
    _followed.set(lines)
    return lines


def lines_of_the_request() -> list[UsageLine]:
    """The list that the monitoring tools follow, or a new one when no tool does."""
    lines = _followed.get()
    return follow_usage() if lines is None else lines


class Meter:
    """One request to an engine. ``close`` gives its line to the register."""

    def __init__(self, target: GatewayTarget, body: Mapping[str, Any] | None = None) -> None:
        self._caller, self._followed = current_caller(), _followed.get()
        self._at = timezone.now()
        self._mode, self._model = target.launch_mode, target.alias
        self._price = budgets.accounts().prices.get(target.alias.casefold())
        self._body = body or {}
        self._usage: dict[str, Any] = {}
        self._pieces = self._characters = 0
        self._milliseconds: int | None = None
        self._images = 0
        self._answered: Mapping[str, Any] = {}
        self._failed = self._closed = False

    def answered_by(self, response: httpx.Response) -> None:
        # Read at the end: a Mac that stops before its first word is replaced.
        self._answered = response.extensions

    def read_event(self, event: ChatSseEvent) -> None:
        """A piece of a streamed answer."""
        calls = [call.get("function") or {} for call in event.tool_call_deltas]
        texts = [event.text, event.reasoning, *(call.get("name") for call in calls), *(call.get("arguments") for call in calls)]
        written = sum(len(text) for text in texts if isinstance(text, str))
        self._pieces += bool(written)
        self._characters += written
        self._usage = event.usage or self._usage
        self._failed = self._failed or event.error is not None

    def read_answer(self, payload: Any, headers: Mapping[str, str] | None = None) -> None:
        """A whole answer. The headers give the length of a recording."""
        if isinstance(payload, dict):
            if isinstance(payload.get("usage"), dict):
                self._usage = payload["usage"]
            if self._mode == "IMAGE":
                self._images = len(payload.get("data") or [])
        seconds = (headers or {}).get(AUDIO_SECONDS_HEADER)
        if seconds is not None:
            self._milliseconds = round(float(seconds) * 1000)

    def engine_stopped(self) -> None:
        """Without a word, the request is not counted."""
        self._failed = True

    def close(self) -> None:
        """The request is over, or the app left. Only the first call counts."""
        if self._closed or not self._caller.is_counted:
            return
        self._closed = True
        # The engine failed before the first word.
        if self._failed and not self._pieces and not self._usage:
            return
        try:
            line = self._line()
            usage.record(line)
            if self._followed is not None:
                self._followed.append(line)
        except Exception:
            # The answer is more important than its count.
            logger.exception("Usage: a request could not be counted")

    def _line(self) -> UsageLine:
        return UsageLine(
            at=self._at, person=self._caller.person_id, key=self._caller.key_id, group=self._caller.group_id,
            mac=self._answered.get("mac"), model=self._model, price=self._price, **self._amounts(),
        )

    def _amounts(self) -> dict[str, Any]:
        if self._mode == "IMAGE":
            return {"images": self._images}
        if self._mode == "TTS":
            return {"characters": len(str(self._body.get("input") or ""))}
        if self._mode == "STT":
            return {"milliseconds": self._milliseconds or 0, "is_estimate": self._milliseconds is None}
        return self._tokens()

    def _tokens(self) -> dict[str, Any]:
        read, written = _whole(self._usage.get("prompt_tokens")), _whole(self._usage.get("completion_tokens"))
        details = self._usage.get("prompt_tokens_details")
        cached = _whole(details.get("cached_tokens")) if isinstance(details, dict) else 0
        given = self._usage.get("prompt_tokens") is not None
        if not given:
            read = _estimate_read(self._body)
            # Fast generation gives several tokens in a piece.
            written = max(self._pieces, estimate_text_tokens(self._characters))
        return {
            "tokens_read": read, "tokens_cached": min(cached, read), "tokens_written": written,
            "is_estimate": not given or self._mode in _COUNTS_ARE_ESTIMATES,
        }


def _whole(value: Any) -> int:
    return max(0, value) if isinstance(value, int) else 0


def _estimate_read(body: Mapping[str, Any]) -> int:
    if body.get("messages"):
        return estimate_chat_tokens(dict(body))
    texts = [body.get(name) for name in _TEXTS]
    parts = [part for text in texts for part in (text if isinstance(text, list) else [text])]
    return estimate_text_tokens(sum(len(str(part)) for part in parts if part))
