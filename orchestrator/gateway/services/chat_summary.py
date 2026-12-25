"""The summary of a long conversation, before it goes to the model (MLX-213).

Only for the names of models where the user turned it on. When a conversation comes close to the limit of
the model, a summary takes the place of its former messages. A summary that fails changes nothing.

The texts are kept in memory only, never in a file or in a log.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

from asgiref.sync import sync_to_async
from fastapi.responses import StreamingResponse
from starlette.responses import Response

from orchestrator.conversation_summary import (
    Count,
    Message,
    Plan,
    SummaryError,
    checked_summary,
    first_message,
    is_nearly_full,
    is_worth_it,
    prepare,
    request_for,
    summary_message,
    tokens_of,
)
from orchestrator.gateway.caller import current_caller
from orchestrator.gateway.chat_extensions import count_vision_images
from orchestrator.gateway.errors import openai_error_envelope
from orchestrator.gateway.identity import NameGuard
from orchestrator.gateway.middleware import say_summary
from orchestrator.gateway.protocol.chat_sse import KEEP_ALIVE
from orchestrator.gateway.protocol.token_estimate import TOKENS_PER_IMAGE
from orchestrator.gateway.request_timing import (
    RequestTimingCollector,
    get_active_collector,
    reset_request_timing,
    stop_following,
)
from orchestrator.gateway.router import CHAT_COMPLETIONS_PATH, GatewayRouteError, GatewayTarget
from orchestrator.gateway.services.chat_request import request_for_engine
from orchestrator.gateway.services.chat_stop import send_chat, sse_data
from orchestrator.gateway.services.http_proxy import forward_request_headers, upstream_url_for_path
from orchestrator.gateway.thinking_control import kwargs_from_openai_chat

logger = logging.getLogger(__name__)

Chat = dict[str, Any]
Send = Callable[[Chat], Awaitable[Response]]

MOST_KEPT = 200
KEPT_SECONDS = 3600.0
# A streamed answer waits this long for the summary, then it starts, and gives a sign of life as often.
KEEP_ALIVE_SECONDS = 10.0
REUSED, WRITTEN, STARTED, FAILED = "reused", "written", "started", "failed"


async def ask_with_summary(target: GatewayTarget, chat: Chat, send: Send) -> Response:
    """Shorten the conversation when it needs it, then ``send`` it."""
    collector = get_active_collector()
    shortening = asyncio.create_task(_shortened(target, chat, collector))
    if chat.get("stream"):
        await asyncio.wait({shortening}, timeout=KEEP_ALIVE_SECONDS)
        if not shortening.done():
            # The headers leave now: how the summary ends is only in Activity.
            say_summary(STARTED)
            return StreamingResponse(_kept_alive(shortening, send, collector), media_type="text/event-stream")
    return await send(await shortening)


async def _kept_alive(
    shortening: asyncio.Task[Chat], send: Send, collector: RequestTimingCollector | None
) -> AsyncIterator[bytes]:
    """A streamed answer that starts before the summary is written. Its errors come in the stream."""
    chunks: Any = None
    try:
        async for sign in signs_of_life(shortening):
            yield sign
        response = await send(shortening.result())
        if not isinstance(response, StreamingResponse):
            yield error_line(response)
            return
        chunks = response.body_iterator
        async for chunk in chunks:
            yield chunk
    except GatewayRouteError as error:
        yield sse_data(error.to_openai_error()) + b"\n"
    finally:
        # When the app leaves, the model stops too.
        shortening.cancel()
        if chunks is not None:
            await chunks.aclose()
        reset_request_timing(collector)


async def signs_of_life(task: asyncio.Task[Any]) -> AsyncIterator[bytes]:
    """What keeps the connection of the app open until the ``task`` ends."""
    while not task.done():
        yield KEEP_ALIVE
        await asyncio.wait({task}, timeout=KEEP_ALIVE_SECONDS)


def error_line(response: Response) -> bytes:
    """The error of the engine, in the shape that a stream has for it."""
    error = json.loads(response.body).get("error")
    if not isinstance(error, dict):  # mlx-lm gives a text alone.
        return sse_data(openai_error_envelope(str(error), "upstream_error")) + b"\n"
    return sse_data({"error": error}) + b"\n"


# --- The conversation ---


@dataclass(frozen=True)
class _Long:
    """A conversation close to the limit of its model."""

    messages: list[Message]
    start: int  # After the instructions.
    prints: list[str]  # Of the messages from ``start``: one for each possible end.
    count: Count
    limit: int
    reserved: int  # What the model reads besides the messages.

    def is_full(self, messages: list[Message]) -> bool:
        return is_nearly_full(tokens_of(messages, self.count) + self.reserved, self.limit)

    def after(self, summary: str, end: int) -> list[Message]:
        """The conversation, with a summary in place of the messages before ``end``."""
        return [*self.messages[:self.start], summary_message(summary), *self.messages[end:]]


async def _shortened(target: GatewayTarget, chat: Chat, collector: RequestTimingCollector | None) -> Chat:
    """The chat to send: with a summary, or the same when it is short or when the summary fails."""
    # The tokens and the times of the summary are not those of the request of the app.
    stop_following()

    def note(what: str, *numbers: int) -> None:
        say_summary(what)
        if collector is not None:
            collector.note_summary(what, *numbers)

    try:
        long = await _in_thread(_long_conversation, target, chat)
        if long is None:
            return chat
        owner = (current_caller().is_administrator, current_caller().person_id, target.alias.casefold())
        known = _memory.longest(owner, long.prints)
        if known:
            summary, done = known
            chat = {**chat, "messages": long.after(summary, long.start + done)}
            note(REUSED)
        plan = await _in_thread(_plan, long, chat["messages"])
        if plan is None:
            return chat
        try:
            summary, numbers = await _written(target, plan, long.count)
        except Exception:
            if not known:
                note(FAILED)
            raise
        # The former summary counts for all the messages that it replaced.
        end = plan.end + len(long.messages) - len(chat["messages"])
        _memory.keep((*owner, long.prints[end - long.start - 1]), summary)
        note(WRITTEN, *numbers)
        return {**chat, "messages": long.after(summary, end)}
    except SummaryError as error:
        logger.warning("No summary of a long conversation: %s", error)
    except Exception as error:
        # Never the message of the error: it can hold a text of the user.
        logger.warning("No summary of a long conversation: %s", type(error).__name__)
    return chat


def _in_thread(work: Callable[..., Any], *given: Any) -> Awaitable[Any]:
    """Counting the tokens of a long conversation takes time: the other requests go on."""
    return sync_to_async(work, thread_sensitive=False)(*given)


def _long_conversation(target: GatewayTarget, chat: Chat) -> _Long | None:
    count, limit = ruler(target.instance_id)
    if limit is None:
        return None
    messages = chat["messages"]
    besides = "\n\n".join(filter(None, [
        json.dumps(chat["tools"], ensure_ascii=False) if chat.get("tools") else "",
        target.special.instructions if target.special else "",
        target.identity.instructions if target.identity else "",
    ]))
    # A token is at least one byte: no need to count the tokens of a short conversation.
    most = len(json.dumps(messages, ensure_ascii=False).encode()) + len(besides.encode())
    if not is_nearly_full(most + count_vision_images(messages) * TOKENS_PER_IMAGE, limit):
        return None
    start = first_message(messages)
    long = _Long(messages, start, _prints(messages[start:]), count, limit, count(besides))
    return long if long.is_full(messages) else None


def ruler(instance_id: int) -> tuple[Count, int | None]:
    """What counts the tokens for this server, and the longest conversation that it accepts, when it is known."""
    from orchestrator.models import InferenceInstance
    from orchestrator.skills import context_tokens, token_counter

    instance = InferenceInstance.every.get(pk=instance_id)
    # A short conversation is never counted: its request does not wait for the tokenizer.
    return lambda text: token_counter(instance)[0](text), context_tokens(instance)


def _prints(messages: list[Message]) -> list[str]:
    """The fingerprint of the conversation after each message."""
    running, prints = hashlib.sha256(), []
    for message in messages:
        running.update(json.dumps(_without_ids(message), sort_keys=True).encode() + b"\n")
        prints.append(running.hexdigest())
    return prints


def _without_ids(message: Message) -> Message:
    """Some apps do not send the same names of calls again."""
    same = {key: value for key, value in message.items() if key != "tool_call_id"}
    if message.get("tool_calls"):
        same["tool_calls"] = [call["function"] for call in message["tool_calls"]]
    return same


def _plan(long: _Long, messages: list[Message]) -> Plan | None:
    """What to summarize, or None when there is still room or when a summary would not help."""
    if not long.is_full(messages):
        return None
    try:
        plan = prepare(messages, long.count, long.limit)
    except SummaryError:
        return None  # The last messages alone are too long.
    return plan if is_worth_it(plan, long.limit) else None


async def _written(target: GatewayTarget, plan: Plan, count: Count) -> tuple[str, tuple[int, int, int]]:
    """The summary, with the tokens read, the tokens written and the seconds that it took.

    Raises:
        SummaryError: the model did not write a good one.
    """
    started = time.monotonic()
    # Without its instructions, that a summary could repeat to the app.
    model = replace(target, special=None, identity=None)
    asked = {"model": target.alias, **request_for(plan)}
    body = request_for_engine(model, asked, asked, thinking=kwargs_from_openai_chat(asked), include_usage=False)
    response = await send_chat(
        model, upstream_url_for_path(model, CHAT_COMPLETIONS_PATH), body, forward_request_headers({}),
    )
    if response.status_code >= 400:
        raise SummaryError(f"The model answered with the error {response.status_code}.")
    payload = json.loads(response.body)
    choice = payload["choices"][0]
    text = choice["message"].get("content") or ""
    if target.identity:
        text = NameGuard(target.identity).feed(text, last=True)
    summary = checked_summary(text, plan, count, is_cut=choice.get("finish_reason") == "length")
    usage = payload.get("usage") or {}
    seconds = round(time.monotonic() - started)
    return summary, (usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0, seconds)


# --- The summaries already written ---


class _Memory:
    """The last summaries, each for one conversation of one person with one name of a model."""

    def __init__(self) -> None:
        self._summaries: OrderedDict[tuple[Any, ...], tuple[str, float]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._summaries)

    def longest(self, owner: tuple[Any, ...], prints: list[str]) -> tuple[str, int] | None:
        """The summary that replaces the most messages, and how many."""
        self.forget_old()
        for size in range(len(prints), 0, -1):
            key = (*owner, prints[size - 1])
            if key in self._summaries:
                summary = self._summaries[key][0]
                self.keep(key, summary)
                return summary, size
        return None

    def keep(self, key: tuple[Any, ...], summary: str) -> None:
        self._summaries[key] = (summary, time.monotonic())
        self._summaries.move_to_end(key)
        while len(self._summaries) > MOST_KEPT:
            self._summaries.popitem(last=False)
        # Even when no other request comes.
        asyncio.get_running_loop().call_later(KEPT_SECONDS + 1, self.forget_old)

    def forget_old(self) -> None:
        oldest = time.monotonic() - KEPT_SECONDS
        while self._summaries and next(iter(self._summaries.values()))[1] < oldest:
            self._summaries.popitem(last=False)

    def clear(self) -> None:
        self._summaries.clear()


_memory = _Memory()
