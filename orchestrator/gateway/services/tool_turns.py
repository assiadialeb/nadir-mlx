"""The tools that Nadir runs itself for a specialized model, while an app waits for the answer (MLX-255).

The model asks, Nadir acts, and the model goes on with the result, as an app would do. The app only receives the words
of the model. Each turn is a request like another: the protection rules read what a tool gave as they read a question.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from asgiref.sync import sync_to_async
from django.utils import timezone
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.responses import Response

from orchestrator.basic_tools import ENOUGH_USAGE, MOST_USAGE_IN_A_ROW
from orchestrator.gateway.caller import current_caller
from orchestrator.gateway.protocol.chat_sse import ChatSseEvent, ToolCallAccumulator, parse_chat_sse_line
from orchestrator.gateway.request_timing import get_active_collector, reset_request_timing
from orchestrator.gateway.router import GatewayRouteError, GatewayTarget
from orchestrator.gateway.services.chat_stop import first_choice, sse_data, sse_lines
from orchestrator.gateway.services.chat_summary import error_line, signs_of_life
from orchestrator.mcp_servers import only_reads
from orchestrator.models import InferenceInstance
from orchestrator.own_usage import Asker
from orchestrator.playground_tools import (
    MOST_CALLS,
    NADIR,
    USAGE,
    Usable,
    described,
    run_on_server,
    usable_tools,
    uses_tools,
    values_of,
)
from orchestrator.tool_actions import note_action

Chat = dict[str, Any]
Calls = list[dict[str, Any]]
Ask = Callable[[Chat], Awaitable[Response]]

# For all the actions of one request. The app waits.
MOST_SECONDS = 300.0
_ENOUGH = (
    "\n\nNadir: no other action is possible for this question. "
    "Answer now with what you know, or say what you cannot do."
)


async def ask_with_tools(target: GatewayTarget, chat: Chat, ask: Ask) -> Response:
    """``ask`` the model, and run the tools that its name can use."""
    special = target.special
    # An app that chooses a tool, or none, means its own.
    if not special or not special.servers or chat.get("tool_choice") not in (None, "auto"):
        return await ask(chat)
    tools = await sync_to_async(_tools_of, thread_sensitive=False)(target, _names(chat.get("tools")))
    if not tools:
        return await ask(chat)
    collector = get_active_collector()
    if collector is not None:
        collector.is_acting = True
    turns = _Turns(target.alias, chat, tools, ask)
    is_streamed = False
    try:
        response = await ask(turns.chat)
        is_streamed = isinstance(response, StreamingResponse)
        if is_streamed:
            return StreamingResponse(turns.stream(response, collector), media_type="text/event-stream")
        return await turns.whole(response)
    finally:
        if collector is not None and not is_streamed:
            collector.is_acting = False


def _tools_of(target: GatewayTarget, taken: set[str]) -> dict[str, Usable]:
    """The tools of the chosen servers, without those of Nadir. A name that the app uses stays its own."""
    if not uses_tools(InferenceInstance.every.get(pk=target.instance_id)):
        return {}
    found = usable_tools([server for server in target.special.servers if server != NADIR])
    return {
        name: usable for name, usable in found.items()
        if name not in taken and (target.special.can_change or only_reads(usable.tool))
    }


def _names(tools: Any) -> set[str]:
    functions = [tool.get("function") for tool in tools or [] if isinstance(tool, dict)]
    return {str(function.get("name")) for function in functions if isinstance(function, dict)}


class _Turns:
    """One request of an app, that can take several turns of the model."""

    def __init__(self, model: str, chat: Chat, tools: dict[str, Usable], ask: Ask) -> None:
        self._model, self._asked, self._tools, self._ask = model, chat, tools, ask
        self._of_the_app = _names(chat.get("tools"))
        self._caller = current_caller()
        # Before the first turn: its line belongs to this question.
        self._asker = Asker(self._caller, timezone.now())
        self._usage_in_a_row = 0
        self._actions, self._end = 0, time.monotonic() + MOST_SECONDS
        self.usage: dict[str, Any] = {}
        self._chunks: Any = None
        self._going_on: asyncio.Task[Response] | None = None
        self.chat = {**chat, "tools": [*(chat.get("tools") or []), *described(tools)]}

    @property
    def _is_over(self) -> bool:
        return self._actions >= MOST_CALLS or time.monotonic() >= self._end

    def for_the_app(self, calls: Calls) -> Calls:
        return [call for call in calls if call["function"]["name"] in self._of_the_app]

    def _must_act(self, calls: Calls) -> bool:
        """When the app has something to do too, it goes first: the model can ask Nadir again after."""
        return bool(calls) and not self.for_the_app(calls) and not self._is_over

    async def _go_on(self, message: dict[str, Any], calls: Calls) -> Response:
        """Run the calls, then give the results to the model."""
        results = []
        for call in calls:
            text = await sync_to_async(self._run, thread_sensitive=False)(call)
            results.append({"role": "tool", "tool_call_id": call["id"], "name": call["function"]["name"], "content": text})
        said = [*self.chat["messages"], {"role": "assistant", **message, "tool_calls": _written(calls)}, *results]
        if self._is_over:
            results[-1]["content"] += _ENOUGH
            self.chat = self._asked  # Without the tools of Nadir.
        self.chat = {**self.chat, "messages": said}
        if collector := get_active_collector():
            collector.start_turn()
        return await self._ask(self.chat)

    def _run(self, call: dict[str, Any]) -> str:
        name, arguments = call["function"]["name"], call["function"]["arguments"]
        usable = self._tools.get(name)
        if usable is None:
            return json.dumps({"error": f"There is no tool named {name[:80]}."}, ensure_ascii=False)
        if self._is_over:
            return json.dumps({"error": "Not done: too many actions for one question."})
        self._usage_in_a_row = self._usage_in_a_row + 1 if name == USAGE else 0
        if self._usage_in_a_row > MOST_USAGE_IN_A_ROW:
            return json.dumps({"error": ENOUGH_USAGE})
        self._actions += 1
        started = time.monotonic()
        result = run_on_server(usable, arguments, self._asker)
        note_action(self._caller, self._model, usable, time.monotonic() - started, has_failed="error" in result)
        return result["text"]

    # --- A whole answer ---

    async def whole(self, response: Response) -> Response:
        while response.status_code < 400:
            payload = json.loads(response.body)
            choice = payload["choices"][0]
            message = choice["message"]
            calls = _readable(message.get("tool_calls") or [])
            self.usage = added(self.usage, payload.get("usage") or {})
            if not self._must_act(calls):
                message["tool_calls"] = self.for_the_app(calls)
                if not message["tool_calls"]:
                    del message["tool_calls"]
                choice["finish_reason"] = ending(choice.get("finish_reason"), message.get("tool_calls"))
                return JSONResponse({**payload, **({"usage": self.usage} if self.usage else {})})
            response = await self._go_on(_said(message.get("content"), message.get("reasoning_content")), calls)
        return response

    # --- A streamed answer ---

    async def stream(self, response: Any, collector: Any) -> AsyncIterator[bytes]:
        self._chunks = response.body_iterator
        try:
            async for shown in self._answer():
                yield shown
        except GatewayRouteError as error:
            yield sse_data(error.to_openai_error()) + b"\n"
        finally:
            # When the app leaves, the model stops too.
            if self._going_on is not None:
                self._going_on.cancel()
            await self._chunks.aclose()
            if collector is not None:
                collector.is_acting = False
                reset_request_timing(collector)

    async def _answer(self) -> AsyncIterator[bytes]:
        turn = _Turn({})
        while True:
            async for line in sse_lines(self._chunks):
                for shown in turn.read(line):
                    yield shown
            if turn.has_failed:
                return
            self.usage = added(self.usage, turn.usage)
            calls = _readable(turn.calls.completed_calls())
            if not self._must_act(calls):
                yield turn.end(self.for_the_app(calls), self.usage)
                return
            self._going_on = asyncio.create_task(self._go_on(_said(turn.text, turn.thoughts), calls))
            async for sign in signs_of_life(self._going_on):
                yield sign
            response = self._going_on.result()
            if not isinstance(response, StreamingResponse):
                yield error_line(response)
                return
            self._chunks, turn = response.body_iterator, _Turn(turn.identity)


class _Turn:
    """What the model streams in one turn. ``identity``: what all the chunks of an answer share, from the first one."""

    def __init__(self, identity: dict[str, Any]) -> None:
        self.identity, self._is_first = identity, not identity
        self._head = identity
        self.text = self.thoughts = ""
        self.calls = ToolCallAccumulator()
        self.usage: dict[str, Any] = {}
        self.has_failed = self._usage_is_alone = False
        self._finish: str | None = None

    def read(self, line: bytes) -> list[bytes]:
        """What the app can see now. The calls and the end wait: they can be for Nadir."""
        if line.startswith(b":"):
            return [line + b"\n\n"]
        event = parse_chat_sse_line(line) or ChatSseEvent()
        if event.error is not None:
            self.has_failed = True
            return [line + b"\n\n"]
        payload, choice = first_choice(line)
        if event.usage:
            self.usage, self._usage_is_alone = event.usage, choice is None
        if choice is None:
            return []
        self.identity = self.identity or {key: payload[key] for key in ("id", "created") if key in payload}
        # The rest, such as the speed, is that of each chunk.
        self._head = {**{key: value for key, value in payload.items() if key not in ("choices", "usage")}, **self.identity}
        self._finish = event.finish_reason or self._finish
        self.calls.ingest(event.tool_call_deltas)
        delta = self._news(choice.get("delta") or {}, event.text or "")
        self.text += event.text or ""
        self.thoughts += event.reasoning or ""
        return [self._chunk({**choice, "delta": delta, "finish_reason": None})] if delta else []

    def _news(self, delta: dict[str, Any], text: str) -> dict[str, Any]:
        """The words for the app. Those said before an action are already shown: these ones follow them."""
        news = {key: value for key, value in delta.items() if key != "tool_calls" and value}
        if not self._is_first:
            news.pop("role", None)
            if text and not self.text:
                news["content"] = "\n\n" + text
        return news

    def end(self, calls: Calls, usage: dict[str, Any]) -> bytes:
        lines = []
        if calls:
            numbered = [{"index": index, **call} for index, call in enumerate(calls)]
            lines.append(self._chunk({"index": 0, "delta": {"tool_calls": numbered}, "finish_reason": None}))
        last = {"index": 0, "delta": {}, "finish_reason": ending(self._finish, calls)}
        if usage and not self._usage_is_alone:
            lines.append(self._chunk(last, usage=usage))
        else:
            lines.append(self._chunk(last))
            if usage:
                lines.append(sse_data({**self._head, "choices": [], "usage": usage}) + b"\n")
        return b"".join([*lines, b"data: [DONE]\n\n"])

    def _chunk(self, choice: dict[str, Any], **more: Any) -> bytes:
        return sse_data({**self._head, "choices": [choice], **more}) + b"\n"


def _said(text: str | None, thoughts: str | None) -> dict[str, Any]:
    # With its thoughts: the engine finds again what it already read.
    return {"content": text or "", **({"reasoning_content": thoughts} if thoughts else {})}


def _readable(calls: Calls) -> Calls:
    """The calls, in the only shape that a conversation keeps."""
    return [
        {"id": call["id"], "type": "function", "function": {
            "name": call["function"]["name"], "arguments": call["function"].get("arguments") or "{}",
        }}
        for call in calls
    ]


def _written(calls: Calls) -> Calls:
    """The engines refuse a conversation where the values of a call cannot be read. The result says what was wrong."""
    return [
        call if values_of(call["function"]["arguments"]) is not None
        else {**call, "function": {**call["function"], "arguments": "{}"}}
        for call in calls
    ]


def ending(finish: str | None, calls: Calls | None) -> str:
    """Why the answer ends, for the app: it does not know the calls of Nadir."""
    if calls:
        return "tool_calls"
    return "stop" if finish in (None, "tool_calls") else finish


def added(usage: dict[str, Any], more: dict[str, Any]) -> dict[str, Any]:
    """The tokens of two turns: the model read and wrote them all."""
    total = dict(more)
    for key, value in usage.items():
        if isinstance(value, dict):
            total[key] = added(value, more.get(key) or {})
        elif isinstance(value, int):
            total[key] = value + (more.get(key) or 0)
    return total
