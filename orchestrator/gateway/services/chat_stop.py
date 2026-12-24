"""Stop sequences, applied by the gateway (MLX-190).

mlx-vlm does not read ``stop`` on its chat endpoint, and mlx-lm does not say which one it met. The
gateway then follows the answer word by word, cuts it, and closes the connection: the model stops too.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

from fastapi.responses import JSONResponse, StreamingResponse
from starlette.responses import Response

from orchestrator.gateway.protocol.chat_sse import ToolCallAccumulator, parse_chat_sse_line
from orchestrator.gateway.protocol.token_estimate import estimate_chat_tokens
from orchestrator.gateway.request_timing import get_active_collector
from orchestrator.gateway.router import GatewayRouteError, GatewayTarget
from orchestrator.gateway.services.engine_gaps import apply_tool_choice
from orchestrator.gateway.services.http_proxy import (
    MSG_BAD_GATEWAY,
    gateway_error,
    proxy_json_post,
    proxy_sse_post,
)


class StopCutter:
    """Cuts a text that comes in pieces at the first stop sequence."""

    def __init__(self, stops: list[str]) -> None:
        self._stops = stops
        self._pending = ""
        self.matched: str | None = None

    def feed(self, text: str, *, last: bool = False) -> str:
        """The text that can be shown. The start of a possible stop sequence waits for its end."""
        self._pending += text
        found = [(self._pending.find(stop), stop) for stop in self._stops if stop in self._pending]
        if found:
            end, self.matched = min(found)
        else:
            end = len(self._pending) - (0 if last else self._start_of_a_stop())
        shown, self._pending = self._pending[:end], self._pending[end:]
        return shown

    def _start_of_a_stop(self) -> int:
        return max(
            (size for stop in self._stops for size in range(1, len(stop)) if self._pending.endswith(stop[:size])),
            default=0,
        )


def stop_list(value: Any) -> list[str]:
    """``stop`` of the OpenAI API: nothing, a text, or a list of texts."""
    stops = [value] if isinstance(value, str) else value or []
    if not isinstance(stops, list) or not all(isinstance(item, str) for item in stops):
        raise GatewayRouteError(400, "invalid_request", "stop must be a text or a list of texts.", "stop")
    return [item for item in stops if item]


async def send_chat(
    target: GatewayTarget,
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    *,
    name_the_stop: bool = False,
) -> Response:
    """Send a chat request to the engine, and apply what the engine does not do itself."""
    body = apply_tool_choice(target, body)
    stops = stop_list(body.get("stop"))
    stream = bool(body.get("stream"))
    if stops and (name_the_stop or target.launch_mode == "MULTIMODAL"):
        response = await _send_and_cut(target, url, body, headers, stops)
    elif stream:
        response = await proxy_sse_post(target, url, body, headers)
    else:
        response = await proxy_json_post(target, url, body, headers)
    return _explain(response, target)


def _explain(response: Response, target: GatewayTarget) -> Response:
    """mlx-lm answers 404 to an image for a model that only reads text, and to a format that it cannot impose."""
    if response.status_code not in (400, 404):
        return response
    body = getattr(response, "body", None) or b""
    if b'"response_format: ' in body:
        error = json.loads(body)
        reason = error.get("detail") or error.get("error")
        return gateway_error(400, "invalid_request", str(reason))
    if b"Only 'text' content type" not in body:
        return response
    return gateway_error(
        400, "invalid_request",
        f"messages: '{target.alias}' reads text only, not images. Use a Multimodal server for them.",
    )


async def _send_and_cut(
    target: GatewayTarget, url: str, body: dict[str, Any], headers: dict[str, str], stops: list[str],
) -> Response:
    if body.get("logprobs"):
        raise GatewayRouteError(
            400, "invalid_request", "logprobs cannot be used with stop on this model. Remove one of them.", "logprobs",
        )
    stream = bool(body.get("stream"))
    collector = get_active_collector()
    sent = {key: value for key, value in body.items() if key != "stop"} | {"stream": True}
    options = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
    if not stream:
        # Gathered here in one answer, which always has its count of tokens.
        options = {"include_usage": True}
        if collector is not None:
            collector.strip_usage_only = False
        sent["stream_options"] = options
    upstream = await proxy_sse_post(target, url, sent, headers)
    if upstream.status_code >= 400:
        return upstream
    show_usage = bool(options.get("include_usage")) and not getattr(collector, "strip_usage_only", False)
    lines = _cut(upstream.body_iterator, StopCutter(stops), estimate_chat_tokens(body) if show_usage else None, collector)
    if stream:
        return StreamingResponse(lines, media_type="text/event-stream")
    return await _gather(lines, target.alias)


async def _cut(
    chunks: AsyncIterator[bytes], cutter: StopCutter, prompt_tokens: int | None, collector: Any,
) -> AsyncIterator[bytes]:
    pieces = 0
    try:
        async for line in sse_lines(chunks):
            payload, choice = first_choice(line)
            if choice is None:
                yield line + b"\n"
                continue
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
            pieces += any(delta.get(key) for key in ("content", "reasoning", "reasoning_content", "tool_calls"))
            last = bool(choice.get("finish_reason") or delta.get("tool_calls"))
            shown = cutter.feed(delta.get("content") or "", last=last)
            choice["delta"] = {**delta, "content": shown}
            if cutter.matched is None:
                yield sse_data(payload)
                continue
            # ``stop_reason`` in a choice: the same word as vLLM, for the apps that read it.
            choice.update(finish_reason="stop", stop_reason=cutter.matched)
            yield sse_data(payload) + b"\n"
            if collector is not None:
                collector.apply_usage({"completion_tokens": pieces})
            if prompt_tokens is not None:
                yield sse_data({**payload, "choices": [], "usage": {
                    "prompt_tokens": prompt_tokens, "completion_tokens": pieces, "total_tokens": prompt_tokens + pieces,
                }}) + b"\n"
            yield b"data: [DONE]\n\n"
            return
    finally:
        # Tells the engine to stop: it would go on until its limit.
        close = getattr(chunks, "aclose", None)
        if close is not None:
            await close()


async def sse_lines(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    buffer = b""
    async for chunk in chunks:
        *lines, buffer = (buffer + chunk).split(b"\n")
        for line in lines:
            yield line
    if buffer:
        yield buffer


def first_choice(line: bytes) -> tuple[dict[str, Any], dict[str, Any] | None]:
    try:
        payload = json.loads(line.removeprefix(b"data:")) if line.startswith(b"data:") else {}
    except json.JSONDecodeError:
        payload = {}
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return payload, choices[0]
    return {}, None


def sse_data(payload: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n"


async def _gather(lines: AsyncIterator[bytes], alias: str) -> Response:
    """One chat answer from its pieces."""
    pieces = [(event, line) async for line in lines if (event := parse_chat_sse_line(line)) is not None]
    error = next((event.error for event, _ in pieces if event.error is not None), None)
    if error is not None:
        return gateway_error(502, "upstream_error", str(error.get("message") or MSG_BAD_GATEWAY))
    calls = ToolCallAccumulator()
    for event, _ in pieces:
        calls.ingest(event.tool_call_deltas)
    thoughts = "".join(event.reasoning or "" for event, _ in pieces)
    message = {
        "role": "assistant",
        "content": "".join(event.text or "" for event, _ in pieces) or None,
        **({"reasoning_content": thoughts} if thoughts else {}),
        **({"tool_calls": calls.completed_calls()} if calls.has_calls() else {}),
    }
    payload, last = next((first_choice(line) for event, line in reversed(pieces) if event.finish_reason), ({}, {}))
    ending = {"finish_reason": "stop", **{key: last[key] for key in ("finish_reason", "stop_reason") if key in (last or {})}}
    usage = next((event.usage for event, _ in reversed(pieces) if event.usage), None)
    return JSONResponse(content={
        **{key: payload[key] for key in ("id", "created") if key in payload},
        "object": "chat.completion",
        "model": alias,
        "choices": [{"index": 0, "message": message, **ending}],
        **({"usage": usage} if usage else {}),
    })
