"""A chat with a model, whatever the API of the app, through its protection rules (MLX-186) and its name (MLX-210).

The four APIs come here: a rule cannot be forgotten in one of them. The question is checked before the
instructions of the user of Nadir join it, and the answer before it is written in the shape of the API.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi.responses import JSONResponse, StreamingResponse
from starlette.responses import Response

from orchestrator.gateway.errors import openai_error_envelope
from orchestrator.gateway.identity import Identity, NameGuard
from orchestrator.gateway.protocol.chat_sse import ToolCallAccumulator
from orchestrator.gateway.request_timing import get_active_collector
from orchestrator.gateway.router import CHAT_COMPLETIONS_PATH, GatewayRouteError, GatewayTarget
from orchestrator.gateway.services.chat_request import request_for_engine, with_instructions
from orchestrator.gateway.services.chat_stop import first_choice, send_chat, sse_data, sse_lines
from orchestrator.gateway.services.chat_summary import ask_with_summary
from orchestrator.gateway.services.http_proxy import forward_request_headers, gateway_error, upstream_url_for_path
from orchestrator.gateway.services.tool_turns import ask_with_tools
from orchestrator.gateway.services.request_media import with_media_inside
from orchestrator.gateway.text_copy import follow_texts
from orchestrator.gateway.text_guard import (
    ANSWER,
    QUESTION,
    AnswerGuard,
    Blocked,
    QuestionGuard,
    Side,
    Values,
    check_sent_to_tool,
)
from orchestrator.protection import BLOCK, OFF, ProtectionError, SizeRule, protection_rules

logger = logging.getLogger(__name__)

BLOCKED, FAILED = "protection_blocked", "protection_failed"
_FAILED_MESSAGE = "A protection rule of Nadir failed: the request is refused. The gateway log says why."
_ABOUT_HIDDEN_VALUES = (
    "Marks such as [EMAIL_1] replace private values that are hidden from you. Write them exactly as they are. "
    "A tool does not get the real value either: if a tool fails because of this, say so."
)
_THOUGHTS = ("reasoning_content", "reasoning")


async def ask_model(
    target: GatewayTarget,
    chat: dict[str, Any],
    asked: dict[str, Any],
    headers: Any,
    *,
    thinking: dict[str, Any],
    include_usage: bool = True,
    name_the_stop: bool = False,
) -> Response:
    """Send a chat to the engine. ``chat`` and ``asked``: see ``request_for_engine``."""

    async def ask(chat: dict[str, Any]) -> Response:
        return await _ask_once(
            target, chat, asked, headers, thinking=thinking, include_usage=include_usage, name_the_stop=name_the_stop,
        )

    return await ask_with_tools(target, chat, ask)


async def _ask_once(
    target: GatewayTarget,
    chat: dict[str, Any],
    asked: dict[str, Any],
    headers: Any,
    *,
    thinking: dict[str, Any],
    include_usage: bool,
    name_the_stop: bool,
) -> Response:
    copy = follow_texts(target, chat, headers)
    try:
        guard = _Guard(target, chat)
        chat = guard.question(chat)
    except (Blocked, ProtectionError) as error:
        return gateway_error(*_refusal(error))
    chat = await with_media_inside(chat)

    async def send(chat: dict[str, Any]) -> Response:
        body = request_for_engine(target, chat, asked, thinking=thinking, include_usage=include_usage)
        url = upstream_url_for_path(target, CHAT_COMPLETIONS_PATH)
        response = await send_chat(target, url, body, forward_request_headers(headers), name_the_stop=name_the_stop)
        if copy is not None and response.status_code < 400:
            copy.marks = guard.marks
            copy.follow_answer(response)
        if response.status_code >= 400 or not guard.reads_the_answer:
            return response
        if isinstance(response, StreamingResponse):
            return StreamingResponse(guard.stream(response.body_iterator), media_type="text/event-stream")
        return guard.whole(response)

    # After the rules: a summary never holds what they hide.
    return await (ask_with_summary(target, chat, send) if target.summarizes else send(chat))


def refuse_unprotected(target: GatewayTarget) -> None:
    """For a route that the rules do not read."""
    if target.rules:
        raise GatewayRouteError(
            400, "unsupported_endpoint", f"'{target.alias}' has protection rules: use {CHAT_COMPLETIONS_PATH}.",
        )


def _refusal(error: Blocked | ProtectionError) -> tuple[int, str, str]:
    """Status, code and message for the app. A failure is written in the log, without any text."""
    collector = get_active_collector()
    if isinstance(error, Blocked):
        status, code, message = 400, BLOCKED, str(error)
    else:
        logger.error("Protection rules: %s", error)
        status, code, message = 500, FAILED, _FAILED_MESSAGE
    if collector is not None:
        collector.set_error(code)
    return status, code, message


class _Guard:
    """The rules of one request, from the question to the end of the answer."""

    def __init__(self, target: GatewayTarget, chat: dict[str, Any]) -> None:
        # Without a rule, a problem in their settings does not stop the model.
        known = protection_rules() if target.rules else {}
        if set(target.rules) - set(known):
            raise ProtectionError("The model asks for a rule that does not exist.")
        rules = {name: known[name] for name in target.rules}
        collector = get_active_collector()
        self._used: set[str] = collector.protection if collector is not None else set()
        self._identity = target.identity
        self._size = next((rule for rule in rules.values() if isinstance(rule, SizeRule)), None)
        self._values = Values()
        self._question = Side(QUESTION, rules, self._used)
        self._answer = Side(ANSWER, rules, self._used)
        self._in_json = (chat.get("response_format") or {}).get("type") not in (None, "text")
        if self._answer.active and chat.get("logprobs"):
            raise Blocked("logprobs cannot be used with protection rules on the answer: they hold its words.")

    @property
    def reads_the_answer(self) -> bool:
        return bool(self._answer.active or self._values.by_mark or (self._identity and self._identity.words))

    @property
    def marks(self) -> dict[str, str]:
        """The values hidden in the question, by the mark that the model reads."""
        return self._values.by_mark

    def question(self, chat: dict[str, Any]) -> dict[str, Any]:
        if not self._question.rules:
            return chat
        guard = QuestionGuard(self._question, self._values)
        messages = guard.messages(chat.get("messages"))
        self._check_size(guard.size)
        if self._values.by_mark:
            messages = with_instructions(messages, _ABOUT_HIDDEN_VALUES)
        return {**chat, "messages": messages}

    def _check_size(self, size: int) -> None:
        rule = self._size
        if rule is None or rule.question == OFF or size <= rule.limit:
            return
        self._used.add(f"size:{rule.question}:{QUESTION}")
        if rule.question == BLOCK:
            raise Blocked(
                f"Blocked by a protection rule of Nadir: the request has {size} characters, {rule.limit} at most."
            )

    def _reader(self) -> _Reader:
        return _Reader(AnswerGuard(self._answer, self._values, in_json=self._in_json), self._identity, self._in_json)

    def _calls(self, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {**call, "function": {
                **call["function"],
                "arguments": check_sent_to_tool(self._answer, self._values, call["function"].get("arguments") or ""),
            }}
            for call in calls
        ]

    def whole(self, response: Response) -> Response:
        payload = json.loads(response.body)
        try:
            for choice in payload.get("choices") or []:
                choice["message"] = self._message(choice.get("message") or {})
        except (Blocked, ProtectionError) as error:
            return gateway_error(*_refusal(error))
        return JSONResponse(content=payload, status_code=response.status_code)

    def _message(self, message: dict[str, Any]) -> dict[str, Any]:
        checked = dict(message)
        for key in ("content", *_THOUGHTS):
            if isinstance(message.get(key), str):
                checked[key] = self._reader().feed(message[key], last=True)
        if message.get("tool_calls"):
            checked["tool_calls"] = self._calls(message["tool_calls"])
        return checked

    async def stream(self, chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
        pieces = _Pieces(self._reader(), self._reader())
        try:
            async for line in sse_lines(chunks):
                for shown in self._shown(line, pieces):
                    yield shown
        except (Blocked, ProtectionError) as error:
            _status, code, message = _refusal(error)
            yield b"data: " + json.dumps(openai_error_envelope(message, code)).encode() + b"\n\n"
        finally:
            # Tells the engine to stop: it would go on until its limit.
            close = getattr(chunks, "aclose", None)
            if close is not None:
                await close()

    def _shown(self, line: bytes, pieces: _Pieces) -> list[bytes]:
        payload, choice = first_choice(line)
        if choice is None:
            # The end, without a last word of the engine: what waits is given first.
            rest = self._rest(pieces) if line.startswith(b"data:") and b"[DONE]" in line else []
            return [*rest, line + b"\n"]
        pieces.latest = payload
        ends = bool(choice.get("finish_reason"))
        delta = choice.get("delta") or {}
        shown = [self._delta(delta, pieces, ends=ends)]
        if _says_the_same(delta, shown[0]) and not pieces.calls.has_calls():
            return [line + b"\n"]
        if not ends:
            return [_chunk(payload, {**choice, "delta": shown[0]})]
        if pieces.calls.has_calls():
            shown.append({"tool_calls": self._calls(pieces.take_calls())})
        before = {key: value for key, value in payload.items() if key != "usage"}
        lines = [_chunk(before, {**choice, "delta": delta, "finish_reason": None}) for delta in shown]
        return [*lines, _chunk(payload, {**choice, "delta": {}})]

    def _delta(self, delta: dict[str, Any], pieces: _Pieces, *, ends: bool) -> dict[str, Any]:
        """A piece of the answer. When a rule reads the calls of tools, they wait for the end, to be read whole."""
        said, calls = delta.get("content") or "", delta.get("tool_calls") or []
        if self._answer.active:
            pieces.calls.ingest(calls)
        # The same thoughts can come under two names, for the apps that know only one.
        names = [name for name in _THOUGHTS if delta.get(name)]
        pieces.thought_names = names or pieces.thought_names
        thought = pieces.thoughts.feed(delta[names[0]] if names else "", last=bool(ends or said or calls))
        others = {key: value for key, value in delta.items() if key not in ("content", *_THOUGHTS)}
        if self._answer.active:
            others.pop("tool_calls", None)
        return {**others, **pieces.as_thoughts(thought), "content": pieces.words.feed(said, last=bool(ends or calls))}

    def _rest(self, pieces: _Pieces) -> list[bytes]:
        thought, text = pieces.thoughts.feed("", last=True), pieces.words.feed("", last=True)
        delta = {
            **pieces.as_thoughts(thought),
            **({"content": text} if text else {}),
            **({"tool_calls": self._calls(pieces.take_calls())} if pieces.calls.has_calls() else {}),
        }
        return [_chunk(pieces.latest, {"index": 0, "delta": delta, "finish_reason": None})] if delta else []


class _Reader:
    """Reads a text of the answer: the protection rules first, then the name of the model."""

    def __init__(self, rules: AnswerGuard, identity: Identity | None, in_json: bool) -> None:
        self._rules, self._names = rules, NameGuard(identity, in_json=in_json) if identity else None

    def feed(self, piece: str, *, last: bool = False) -> str:
        text = self._rules.feed(piece, last=last)
        return self._names.feed(text, last=last) if self._names else text


class _Pieces:
    """What a streamed answer has said so far."""

    def __init__(self, words: _Reader, thoughts: _Reader) -> None:
        self.words, self.thoughts, self.calls = words, thoughts, ToolCallAccumulator()
        self.thought_names = [_THOUGHTS[0]]
        self.latest: dict[str, Any] = {}

    def as_thoughts(self, text: str) -> dict[str, str]:
        return dict.fromkeys(self.thought_names, text) if text else {}

    def take_calls(self) -> list[dict[str, Any]]:
        calls, self.calls = self.calls.completed_calls(), ToolCallAccumulator()
        return calls


def _chunk(payload: dict[str, Any], choice: dict[str, Any]) -> bytes:
    return sse_data({**payload, "choices": [choice]}) + b"\n"


def _says_the_same(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """Nothing was hidden and nothing waits: the piece can go as the engine wrote it."""
    return {key: value for key, value in before.items() if value} == {key: value for key, value in after.items() if value}
