"""Proxy OpenAI Responses API requests via chat completions upstream."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

from fastapi.responses import JSONResponse, StreamingResponse
from starlette.responses import Response

from orchestrator.gateway.chat_extensions import prepare_chat_upstream_body
from orchestrator.gateway.request_timing import reset_request_timing, start_request_timing
from orchestrator.gateway.protocol.chat_sse import AccumulatedToolCall, ToolCallAccumulator, parse_chat_sse_line
from orchestrator.gateway.protocol.responses_translate import (
    build_response_stream_events,
    chat_completion_to_response,
    custom_tool_names,
    next_sequence,
    response_ending,
    responses_request_to_chat,
    tool_call_item,
)
from orchestrator.gateway.router import CHAT_COMPLETIONS_PATH
from orchestrator.gateway.services.chat_proxy import validate_chat_target
from orchestrator.gateway.services.chat_stop import send_chat
from orchestrator.gateway.services.http_proxy import (
    forward_request_headers,
    resolve_target_from_body,
    upstream_url_for_path,
)
from orchestrator.reasoning_levels import level_for

EVENT_OUTPUT_ITEM_ADDED = "response.output_item.added"
EVENT_OUTPUT_ITEM_DONE = "response.output_item.done"


async def proxy_responses_create(body: dict[str, Any], headers: Any) -> Response:
    """Translate Responses → chat completions, then map the result back."""
    chat_body = responses_request_to_chat(body)
    custom_tools = custom_tool_names(body)
    stream = bool(chat_body.get("stream"))
    collector = start_request_timing(endpoint="/v1/responses", stream=stream)
    try:
        target = await resolve_target_from_body(chat_body)
        validate_chat_target(target, chat_body, "responses")
        request_headers = forward_request_headers(headers)
        url = upstream_url_for_path(target, CHAT_COMPLETIONS_PATH)
        from orchestrator.gateway.thinking_control import kwargs_from_responses

        upstream_body = prepare_chat_upstream_body(
            chat_body,
            target.upstream_model,
            force_include_usage=True,
            chat_template_kwargs=kwargs_from_responses(body),
            reasoning_effort=level_for(target.reasoning_levels, target.reasoning_level, body),
        )

        if stream:
            upstream = await send_chat(target, url, upstream_body, request_headers)
            if upstream.status_code >= 400:
                reset_request_timing(collector)
                return upstream
            return StreamingResponse(
                _translate_chat_sse_to_responses(
                    upstream.body_iterator,
                    client_model_alias=target.alias,
                    custom_tools=custom_tools,
                ),
                media_type="text/event-stream",
                status_code=200,
            )

        upstream = await send_chat(target, url, upstream_body, request_headers)
        if upstream.status_code >= 400:
            return upstream
        chat_payload = json.loads(upstream.body)
        response_payload = chat_completion_to_response(
            chat_payload,
            client_model_alias=target.alias,
            custom_tools=custom_tools,
        )
        return JSONResponse(status_code=200, content=response_payload)
    finally:
        if not stream:
            reset_request_timing(collector)


async def _translate_chat_sse_to_responses(
    chunks: AsyncIterator[bytes],
    *,
    client_model_alias: str,
    custom_tools: frozenset[str] = frozenset(),
) -> AsyncIterator[bytes]:
    meta = build_response_stream_events(
        client_model_alias=client_model_alias,
        response_id="",
    )
    meta["response_id"] = f"resp_{meta['message_id'][4:]}"
    meta["tools"] = ToolCallAccumulator()
    meta["custom_tools"] = custom_tools
    meta["tool_item_ids"] = {}
    meta["tool_output_indexes"] = {}
    meta["tool_call_ids"] = {}
    meta["next_output_index"] = 0
    meta["message_opened"] = False
    meta["reasoning_opened"] = False
    meta["reasoning_part_opened"] = False
    meta["reasoning"] = ""
    meta["reasoning_seq"] = 0
    meta["completed_output_items"] = []
    meta["reasoning_id"] = f"rs_{meta['message_id'][4:]}"
    yield _sse_event(
        "response.created",
        {
            "type": "response.created",
            "sequence_number": next_sequence(meta),
            "response": {
                "id": meta["response_id"],
                "object": "response",
                "created_at": meta["created_at"],
                "status": "in_progress",
                "model": client_model_alias,
                "output": [],
            },
        },
    )

    buffer = b""
    async for chunk in chunks:
        buffer += chunk
        events, buffer, failed = _drain_sse_buffer(buffer, meta)
        for event in events:
            yield event
        if failed:
            yield _failed_event(meta, client_model_alias)
            return

    if buffer and not meta.get("failed"):
        for event in _map_chat_sse_line(buffer, meta):
            yield event
        if meta.get("failed"):
            yield _failed_event(meta, client_model_alias)
            return

    for event in _stream_close_events(meta, client_model_alias):
        yield event


def _drain_sse_buffer(
    buffer: bytes,
    meta: dict[str, Any],
) -> tuple[list[bytes], bytes, bool]:
    events: list[bytes] = []
    while b"\n" in buffer:
        line, buffer = buffer.split(b"\n", 1)
        events.extend(_map_chat_sse_line(line, meta))
        if meta.get("failed"):
            return events, buffer, True
    return events, buffer, False


def _ensure_message_opened(meta: dict[str, Any]) -> list[bytes]:
    if meta.get("message_opened"):
        return []
    meta["message_opened"] = True
    meta["output_index"] = int(meta["next_output_index"])
    meta["next_output_index"] = int(meta["output_index"]) + 1
    return [
        _sse_event(
            EVENT_OUTPUT_ITEM_ADDED,
            {
                "type": EVENT_OUTPUT_ITEM_ADDED,
                "sequence_number": next_sequence(meta),
                "output_index": meta["output_index"],
                "item": {
                    "id": meta["message_id"],
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            },
        ),
        _sse_event(
            "response.content_part.added",
            {
                "type": "response.content_part.added",
                "sequence_number": next_sequence(meta),
                "item_id": meta["message_id"],
                "output_index": meta["output_index"],
                "content_index": 0,
                "part": {"type": "output_text", "text": ""},
            },
        ),
    ]


def _ensure_reasoning_opened(meta: dict[str, Any]) -> list[bytes]:
    if meta.get("reasoning_opened"):
        return []
    meta["reasoning_opened"] = True
    meta["reasoning_part_opened"] = False
    meta["reasoning"] = ""
    meta["reasoning_output_index"] = int(meta["next_output_index"])
    meta["next_output_index"] = int(meta["reasoning_output_index"]) + 1
    reasoning_seq = int(meta.get("reasoning_seq", 0))
    meta["reasoning_seq"] = reasoning_seq + 1
    if reasoning_seq:
        meta["reasoning_id"] = f"rs_{meta['message_id'][4:]}_{reasoning_seq}"
    return [
        _sse_event(
            EVENT_OUTPUT_ITEM_ADDED,
            {
                "type": EVENT_OUTPUT_ITEM_ADDED,
                "sequence_number": next_sequence(meta),
                "output_index": meta["reasoning_output_index"],
                "item": {
                    "id": meta["reasoning_id"],
                    "type": "reasoning",
                    "status": "in_progress",
                    "summary": [],
                },
            },
        )
    ]


def _ensure_reasoning_part_opened(meta: dict[str, Any]) -> list[bytes]:
    if meta.get("reasoning_part_opened"):
        return []
    meta["reasoning_part_opened"] = True
    return [
        _sse_event(
            "response.reasoning_summary_part.added",
            {
                "type": "response.reasoning_summary_part.added",
                "sequence_number": next_sequence(meta),
                "item_id": meta["reasoning_id"],
                "output_index": meta["reasoning_output_index"],
                "summary_index": 0,
                "part": {"type": "summary_text", "text": ""},
            },
        )
    ]


def _stream_close_events(meta: dict[str, Any], client_model_alias: str) -> list[bytes]:
    usage = meta.get("usage") if isinstance(meta.get("usage"), dict) else {}
    ending = response_ending(meta.get("finish_reason"))
    events: list[bytes] = []
    events.extend(_close_reasoning_events(meta))
    if meta.get("message_opened"):
        message_item = {
            "id": meta["message_id"],
            "type": "message",
            "role": "assistant",
            "status": ending["status"],
            "content": [{"type": "output_text", "text": meta.get("text", "")}],
        }
        events.extend(
            [
                _sse_event(
                    "response.output_text.done",
                    {
                        "type": "response.output_text.done",
                        "sequence_number": next_sequence(meta),
                        "item_id": meta["message_id"],
                        "output_index": meta["output_index"],
                        "content_index": 0,
                        "text": meta.get("text", ""),
                    },
                ),
                _sse_event(
                    "response.content_part.done",
                    {
                        "type": "response.content_part.done",
                        "sequence_number": next_sequence(meta),
                        "item_id": meta["message_id"],
                        "output_index": meta["output_index"],
                        "content_index": 0,
                        "part": {"type": "output_text", "text": meta.get("text", "")},
                    },
                ),
                _sse_event(
                    EVENT_OUTPUT_ITEM_DONE,
                    {
                        "type": EVENT_OUTPUT_ITEM_DONE,
                        "sequence_number": next_sequence(meta),
                        "output_index": meta["output_index"],
                        "item": message_item,
                    },
                ),
            ]
        )
        _record_completed_output_item(meta, int(meta["output_index"]), message_item)
    events.extend(_close_tool_call_events(meta, ending["status"]))
    output_items = _ordered_completed_output_items(meta)
    events.append(
        _sse_event(
            f"response.{ending['status']}",
            {
                "type": f"response.{ending['status']}",
                "sequence_number": next_sequence(meta),
                "response": {
                    "id": meta["response_id"],
                    "object": "response",
                    "created_at": meta["created_at"],
                    **ending,
                    "model": client_model_alias,
                    "output": output_items,
                    "usage": {
                        "input_tokens": usage.get("prompt_tokens", 0),
                        "output_tokens": usage.get("completion_tokens", 0),
                        "total_tokens": usage.get("total_tokens", 0),
                    },
                },
            },
        )
    )
    return events


def _record_completed_output_item(
    meta: dict[str, Any],
    output_index: int,
    item: dict[str, Any],
) -> None:
    meta.setdefault("completed_output_items", []).append(
        {"output_index": output_index, "item": item}
    )


def _ordered_completed_output_items(meta: dict[str, Any]) -> list[dict[str, Any]]:
    entries = list(meta.get("completed_output_items") or [])
    entries.sort(key=lambda entry: int(entry.get("output_index", 0)))
    return [entry["item"] for entry in entries if isinstance(entry.get("item"), dict)]


def _close_reasoning_events(meta: dict[str, Any]) -> list[bytes]:
    if not meta.get("reasoning_opened"):
        return []
    events: list[bytes] = []
    # OpenAI order: summary_text.done → summary_part.done → output_item.done
    events.append(
        _sse_event(
            "response.reasoning_summary_text.done",
            {
                "type": "response.reasoning_summary_text.done",
                "sequence_number": next_sequence(meta),
                "item_id": meta["reasoning_id"],
                "output_index": meta["reasoning_output_index"],
                "summary_index": 0,
                "text": meta.get("reasoning", ""),
            },
        )
    )
    if meta.get("reasoning_part_opened"):
        events.append(
            _sse_event(
                "response.reasoning_summary_part.done",
                {
                    "type": "response.reasoning_summary_part.done",
                    "sequence_number": next_sequence(meta),
                    "item_id": meta["reasoning_id"],
                    "output_index": meta["reasoning_output_index"],
                    "summary_index": 0,
                    "part": {
                        "type": "summary_text",
                        "text": meta.get("reasoning", ""),
                    },
                },
            )
        )
        meta["reasoning_part_opened"] = False
    completed_item = {
        "id": meta["reasoning_id"],
        "type": "reasoning",
        "status": "completed",
        "summary": [{"type": "summary_text", "text": meta.get("reasoning", "")}],
    }
    events.append(
        _sse_event(
            EVENT_OUTPUT_ITEM_DONE,
            {
                "type": EVENT_OUTPUT_ITEM_DONE,
                "sequence_number": next_sequence(meta),
                "output_index": meta["reasoning_output_index"],
                "item": completed_item,
            },
        )
    )
    _record_completed_output_item(
        meta,
        int(meta["reasoning_output_index"]),
        completed_item,
    )
    meta["reasoning_opened"] = False
    return events


def _close_tool_call_events(meta: dict[str, Any], status: str) -> list[bytes]:
    tools: ToolCallAccumulator = meta["tools"]
    events: list[bytes] = []
    for call in tools.completed_calls():
        openai_index = int(call.get("index", 0))
        item = tool_call_item(meta["tool_item_ids"].get(openai_index) or call["id"], call, meta["custom_tools"], status)
        output_index = meta["tool_output_indexes"].get(openai_index, meta["next_output_index"])
        place = {"item_id": item["id"], "output_index": output_index}
        if item["type"] == "custom_tool_call":
            # In one piece: the model writes it inside JSON, that the app must not see.
            events.append(_numbered("response.custom_tool_call_input.delta", meta, {**place, "delta": item["input"]}))
            events.append(_numbered("response.custom_tool_call_input.done", meta, {**place, "input": item["input"]}))
        else:
            events.append(
                _numbered("response.function_call_arguments.done", meta, {**place, "arguments": item["arguments"]})
            )
        events.append(_numbered(EVENT_OUTPUT_ITEM_DONE, meta, {"output_index": output_index, "item": item}))
        _record_completed_output_item(meta, int(output_index), item)
    return events


def _numbered(name: str, meta: dict[str, Any], fields: dict[str, Any]) -> bytes:
    return _sse_event(name, {"type": name, "sequence_number": next_sequence(meta), **fields})


def _failed_event(meta: dict[str, Any], client_model_alias: str) -> bytes:
    return _sse_event(
        "response.failed",
        {
            "type": "response.failed",
            "sequence_number": next_sequence(meta),
            "response": {
                "id": meta["response_id"],
                "object": "response",
                "created_at": meta["created_at"],
                "status": "failed",
                "model": client_model_alias,
                "output": [],
                "error": {
                    "message": meta.get("error_message") or "Upstream stream error",
                    "type": "server_error",
                },
            },
        },
    )


def _map_chat_sse_line(line: bytes, meta: dict[str, Any]) -> list[bytes]:
    parsed = parse_chat_sse_line(line)
    if parsed is None or parsed.done:
        return []
    if parsed.error is not None:
        meta["failed"] = True
        meta["error_message"] = str(parsed.error.get("message") or "Upstream stream error")
        return []
    if parsed.usage is not None:
        meta["usage"] = parsed.usage
    if parsed.finish_reason:
        meta["finish_reason"] = parsed.finish_reason

    events: list[bytes] = []
    if parsed.reasoning:
        events.extend(_ensure_reasoning_opened(meta))
        events.extend(_ensure_reasoning_part_opened(meta))
        meta["reasoning"] = str(meta.get("reasoning", "")) + parsed.reasoning
        events.append(
            _sse_event(
                "response.reasoning_summary_text.delta",
                {
                    "type": "response.reasoning_summary_text.delta",
                    "sequence_number": next_sequence(meta),
                    "item_id": meta["reasoning_id"],
                    "output_index": meta["reasoning_output_index"],
                    "summary_index": 0,
                    "delta": parsed.reasoning,
                },
            )
        )
    if parsed.text:
        events.extend(_close_reasoning_events(meta))
        events.extend(_ensure_message_opened(meta))
        meta["text"] = str(meta.get("text", "")) + parsed.text
        events.append(
            _sse_event(
                "response.output_text.delta",
                {
                    "type": "response.output_text.delta",
                    "sequence_number": next_sequence(meta),
                    "item_id": meta["message_id"],
                    "output_index": meta["output_index"],
                    "content_index": 0,
                    "delta": parsed.text,
                },
            )
        )
    if parsed.tool_call_deltas:
        events.extend(_close_reasoning_events(meta))
        events.extend(_map_tool_call_deltas(parsed.tool_call_deltas, meta))
    return events


def _map_tool_call_deltas(
    deltas: list[dict[str, Any]],
    meta: dict[str, Any],
) -> list[bytes]:
    tools: ToolCallAccumulator = meta["tools"]
    events: list[bytes] = []
    for call, fragment in tools.ingest(deltas):
        if call.index not in meta["tool_item_ids"]:
            if not call.name:
                continue
            events.append(_open_tool_call(call, meta))
        if fragment and call.name not in meta["custom_tools"]:
            place = {"item_id": meta["tool_item_ids"][call.index], "output_index": meta["tool_output_indexes"][call.index]}
            events.append(_numbered("response.function_call_arguments.delta", meta, {**place, "delta": fragment}))
    return events


def _open_tool_call(call: AccumulatedToolCall, meta: dict[str, Any]) -> bytes:
    call_id = call.id or f"call_{call.index}"
    output_index = int(meta["next_output_index"])
    meta["next_output_index"] = output_index + 1
    meta["tool_item_ids"][call.index] = f"fc_{call.id or call.index}"
    meta["tool_output_indexes"][call.index] = output_index
    meta["tool_call_ids"][call.index] = call_id
    is_custom = call.name in meta["custom_tools"]
    item = {
        "id": meta["tool_item_ids"][call.index],
        "type": "custom_tool_call" if is_custom else "function_call",
        "call_id": call_id,
        "name": call.name,
        "input" if is_custom else "arguments": "",
        "status": "in_progress",
    }
    return _numbered(EVENT_OUTPUT_ITEM_ADDED, meta, {"output_index": output_index, "item": item})


def _sse_event(event_name: str, payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, separators=(",", ":"))
    return f"event: {event_name}\ndata: {body}\n\n".encode()
