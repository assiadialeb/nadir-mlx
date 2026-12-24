"""Anthropic Messages API ↔ Chat Completions translation."""

from __future__ import annotations

import json
import uuid
from typing import Any

from orchestrator.gateway.protocol.anthropic_content import (
    check_body_fields,
    read_blocks,
    read_format,
    read_messages,
    read_stop_sequences,
    read_tools,
)
from orchestrator.gateway.protocol.chat_sse import (  # noqa: F401 — re-export
    chat_sse_delta_text,
    chat_sse_finish_reason,
)
from orchestrator.gateway.protocol.request_checks import warn_ignored
from orchestrator.gateway.protocol.stable_json import (
    stable_json_dumps,
    stabilize_chat_tools,
)
from orchestrator.gateway.protocol.token_estimate import estimate_chat_tokens
from orchestrator.gateway.router import GatewayRouteError


def anthropic_request_to_chat(body: dict[str, Any]) -> dict[str, Any]:
    """Translate Anthropic ``/v1/messages`` body to chat.completions."""
    model = _require_model(body)
    max_tokens = _require_max_tokens(body)
    check_body_fields(body)
    chat: dict[str, Any] = {
        "model": model,
        "messages": _chat_messages(body),
        "max_tokens": max_tokens,
    }
    _copy_optional_sampling_fields(chat, body)
    _copy_tools(chat, body)
    return chat


def readable_request(body: dict[str, Any]) -> dict[str, Any]:
    """The same Anthropic request with only parts that an engine reads: documents are now text."""
    readable = {**body, "messages": read_messages(_require_messages(body))}
    if body.get("system") is not None:
        readable["system"] = read_blocks(body["system"], "system", images=False)
    if body.get("tools") is not None:
        readable["tools"] = read_tools(body["tools"])
    return readable


def _chat_messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    messages_in = read_messages(_require_messages(body))
    messages: list[dict[str, Any]] = []
    if body.get("system") is not None:
        _append_system_message(messages, read_blocks(body["system"], "system", images=False))
    for item in messages_in:
        converted = _anthropic_message_to_chat(item)
        if isinstance(converted, list):
            messages.extend(converted)
        else:
            messages.append(converted)
    return messages


def chat_usage_to_anthropic_usage(usage: dict[str, Any]) -> dict[str, Any]:
    """Map OpenAI-style chat ``usage`` to Anthropic Messages ``usage``."""
    prompt_raw = usage.get("prompt_tokens")
    completion_raw = usage.get("completion_tokens")
    prompt_tokens = prompt_raw if isinstance(prompt_raw, int) else 0
    output_tokens = completion_raw if isinstance(completion_raw, int) else 0

    cached_read = 0
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        cached_raw = details.get("cached_tokens")
        if isinstance(cached_raw, int) and cached_raw > 0:
            cached_read = min(cached_raw, prompt_tokens)

    input_tokens = max(0, prompt_tokens - cached_read)
    anthropic_usage: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
    if cached_read > 0:
        anthropic_usage["cache_read_input_tokens"] = cached_read
    return anthropic_usage


def chat_completion_to_anthropic(
    chat_payload: dict[str, Any],
    *,
    client_model_alias: str,
    include_thinking: bool = False,
) -> dict[str, Any]:
    """Translate chat.completion JSON into Anthropic Messages response."""
    message, stop_reason, stop_sequence = _first_choice_message_and_stop(chat_payload)
    content = _assistant_content_blocks(message, include_thinking=include_thinking)
    usage = chat_payload.get("usage") if isinstance(chat_payload.get("usage"), dict) else {}
    return {
        "id": new_anthropic_message_id(),
        "type": "message",
        "role": "assistant",
        "model": client_model_alias,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": chat_usage_to_anthropic_usage(usage),
    }


def estimate_anthropic_token_count(body: dict[str, Any]) -> dict[str, Any]:
    """A guess, for the models that do not count the tokens of a request themselves."""
    chat = {"messages": _chat_messages(body)}
    _copy_tools(chat, {"tools": body.get("tools")})
    return {"input_tokens": estimate_chat_tokens(chat), "model": _require_model(body)}


def _first_choice_message_and_stop(
    chat_payload: dict[str, Any],
) -> tuple[dict[str, Any], str, str | None]:
    message: dict[str, Any] = {}
    stop_reason = "end_turn"
    choices = chat_payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return message, stop_reason, None
    raw_message = choices[0].get("message")
    if isinstance(raw_message, dict):
        message = raw_message
    stop_sequence = choices[0].get("stop_reason")
    if isinstance(stop_sequence, str):
        return message, "stop_sequence", stop_sequence
    return message, _finish_to_stop_reason(choices[0].get("finish_reason"), message), None


def _assistant_content_blocks(
    message: dict[str, Any],
    *,
    include_thinking: bool = False,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    if include_thinking:
        thinking = message.get("reasoning_content") or message.get("reasoning")
        if isinstance(thinking, str) and thinking:
            content.append({"type": "thinking", "thinking": thinking})
    text = message.get("content")
    if isinstance(text, str) and text:
        content.append({"type": "text", "text": text})
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for call in tool_calls:
            block = _tool_call_to_tool_use(call)
            if block is not None:
                content.append(block)
    if not content:
        content.append({"type": "text", "text": ""})
    return content


def anthropic_error_envelope(message: str, error_type: str = "invalid_request_error") -> dict[str, Any]:
    """Build Anthropic-shaped ``{"type":"error","error":{...}}`` payload."""
    return {
        "type": "error",
        "error": {
            "type": error_type,
            "message": message,
        },
    }


def anthropic_error_type_for_code(code: str) -> str:
    mapping = {
        "invalid_api_key": "authentication_error",
        "invalid_model": "invalid_request_error",
        "invalid_request": "invalid_request_error",
        "not_implemented": "invalid_request_error",
        "model_not_found": "not_found_error",
        "model_unavailable": "api_error",
        "gateway_timeout": "api_error",
        "bad_gateway": "api_error",
        "gateway_error": "api_error",
        "upstream_error": "api_error",
        "insufficient_quota": "rate_limit_error",
        "rate_limit_exceeded": "rate_limit_error",
    }
    return mapping.get(code, "api_error")


def _require_model(body: dict[str, Any]) -> str:
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise GatewayRouteError(
            status_code=400,
            code="invalid_model",
            message="The model field is required.",
            param="model",
        )
    return model.strip()


def _require_max_tokens(body: dict[str, Any]) -> int:
    max_tokens = body.get("max_tokens")
    if not isinstance(max_tokens, int) or max_tokens <= 0:
        raise GatewayRouteError(
            status_code=400,
            code="invalid_request",
            message="max_tokens is required and must be a positive integer.",
            param="max_tokens",
        )
    return max_tokens


def _require_messages(body: dict[str, Any]) -> list[Any]:
    messages_in = body.get("messages")
    if not isinstance(messages_in, list) or not messages_in:
        raise GatewayRouteError(
            status_code=400,
            code="invalid_request",
            message="messages must be a non-empty array.",
            param="messages",
        )
    return messages_in


def _append_system_message(messages: list[dict[str, Any]], system: list[Any]) -> None:
    text = _blocks_to_text(system)
    if text.strip():
        messages.append({"role": "system", "content": text})


def _copy_optional_sampling_fields(chat: dict[str, Any], body: dict[str, Any]) -> None:
    if "temperature" in body:
        chat["temperature"] = body["temperature"]
    if "top_p" in body:
        chat["top_p"] = body["top_p"]
    if body.get("top_k") is not None:
        chat["top_k"] = body["top_k"]
    if stops := read_stop_sequences(body.get("stop_sequences")):
        chat["stop"] = stops
    if response_format := read_format(body):
        chat["response_format"] = response_format
    if body.get("stream"):
        chat["stream"] = True


def _copy_tools(chat: dict[str, Any], body: dict[str, Any]) -> None:
    if tools := read_tools(body.get("tools")):
        chat["tools"] = stabilize_chat_tools([_anthropic_tool_to_openai(tool) for tool in tools])
    if body.get("tool_choice") is not None:
        chat["tool_choice"] = _anthropic_tool_choice_to_openai(body["tool_choice"])


def _anthropic_tool_to_openai(tool: dict[str, Any]) -> dict[str, Any]:
    parameters = (
        tool.get("input_schema")
        if isinstance(tool.get("input_schema"), dict)
        else {}
    )
    return {
        "type": "function",
        "function": {
            "name": tool.get("name"),
            "description": tool.get("description") or "",
            "parameters": parameters,
        },
    }


def _anthropic_tool_choice_to_openai(tool_choice: Any) -> Any:
    """``disable_parallel_tool_use`` is left out: the engines have no such setting."""
    choice = tool_choice if isinstance(tool_choice, dict) else {"type": tool_choice}
    if choice.get("disable_parallel_tool_use"):
        warn_ignored("tool_choice.disable_parallel_tool_use")
    kind, name = choice.get("type"), choice.get("name")
    if kind == "tool" and isinstance(name, str) and name:
        return {"type": "function", "function": {"name": name}}
    for anthropic, openai in (("auto", "auto"), ("any", "required"), ("none", "none")):
        if kind == anthropic:
            return openai
    raise GatewayRouteError(
        status_code=400,
        code="invalid_request",
        message="tool_choice must have the type auto, any or none, or the type tool with a name.",
        param="tool_choice",
    )


def _anthropic_message_to_chat(item: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    role = str(item.get("role") or "user")
    content = item.get("content")
    if isinstance(content, str):
        return {"role": role, "content": content}

    tool_results = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
    if tool_results:
        return _tool_results_and_followup(role, content, tool_results)

    tool_uses = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
    if tool_uses:
        return _assistant_tool_use_message(content, tool_uses)

    return _role_content_with_optional_thinking(role, content)


def _tool_results_and_followup(
    role: str,
    content: list[Any],
    tool_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Map tool_result blocks, then keep any trailing text/image as a user message.

    The engines only read the images of the user: those of a tool go in that message too, after
    the results, because nothing can come between them.
    """
    messages: list[dict[str, Any]] = []
    followup: list[Any] = []
    for block in tool_results:
        call_id, parts = str(block.get("tool_use_id") or ""), block["content"]
        images = _of_type(parts, "image")
        text = _blocks_to_text(parts)
        if images:
            text = text or "The result is in the images of the next message."
            followup.extend([{"type": "text", "text": f"Images of the tool result {call_id}:"}, *images])
        messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
    followup.extend(
        block
        for block in content
        if not (isinstance(block, dict) and block.get("type") == "tool_result")
    )
    if not followup:
        return messages
    followup_message = _role_content_with_optional_thinking(role, followup)
    if (
        followup_message.get("content") not in (None, "")
        or followup_message.get("reasoning_content")
    ):
        messages.append(followup_message)
    return messages


def _assistant_tool_use_message(
    content: list[Any],
    tool_uses: list[dict[str, Any]],
) -> dict[str, Any]:
    text = _blocks_to_text(content)
    thinking = _blocks_to_thinking(content)
    message: dict[str, Any] = {
        "role": "assistant",
        "content": text or None,
        "tool_calls": [
            {
                "id": str(block.get("id") or new_anthropic_message_id()),
                "type": "function",
                "function": {
                    "name": str(block.get("name") or ""),
                    "arguments": stable_json_dumps(block.get("input") or {}),
                },
            }
            for block in tool_uses
        ],
    }
    if thinking:
        message["reasoning_content"] = thinking
    return message


def _role_content_with_optional_thinking(role: str, content: list[Any]) -> dict[str, Any]:
    thinking = _blocks_to_thinking(content)
    result: dict[str, Any] = {
        "role": role,
        "content": _text_and_images(content) if _of_type(content, "image") else _blocks_to_text(content),
    }
    if thinking:
        result["reasoning_content"] = thinking
    return result


def _of_type(blocks: list[Any], kind: str) -> list[dict[str, Any]]:
    return [block for block in blocks if isinstance(block, dict) and block.get("type") == kind]


def _text_and_images(content: list[Any]) -> list[dict[str, Any]]:
    """In the order of the app: a text can speak of the image just before it."""
    parts: list[dict[str, Any]] = []
    for block in content:
        if block["type"] == "image":
            parts.append(_image_block_to_openai(block["source"]))
        elif text := _blocks_to_text([block]):
            parts.append({"type": "text", "text": text})
    return parts


def _image_block_to_openai(source: dict[str, Any]) -> dict[str, Any]:
    """The source is already checked: base64 data, or a web address."""
    url = source.get("url") or f"data:{source.get('media_type') or 'image/png'};base64,{source.get('data')}"
    return {"type": "image_url", "image_url": {"url": url}}


def _blocks_to_text(blocks: list[Any]) -> str:
    texts: list[str] = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            texts.append(str(block.get("text") or ""))
        elif isinstance(block, str):
            texts.append(block)
    return "".join(texts)


def _blocks_to_thinking(blocks: list[Any]) -> str:
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "thinking":
            parts.append(str(block.get("thinking") or ""))
    return "".join(parts)


def _finish_to_stop_reason(finish: Any, message: dict[str, Any]) -> str:
    if finish == "length":
        return "max_tokens"
    if finish == "tool_calls" or (
        isinstance(message.get("tool_calls"), list) and message.get("tool_calls")
    ):
        return "tool_use"
    return "end_turn"


def _tool_call_to_tool_use(call: Any) -> dict[str, Any] | None:
    if not isinstance(call, dict):
        return None
    function = call.get("function") if isinstance(call.get("function"), dict) else {}
    name = function.get("name")
    if not isinstance(name, str) or not name:
        return None
    arguments = function.get("arguments")
    parsed: Any = {}
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            parsed = {"raw": arguments}
    elif isinstance(arguments, dict):
        parsed = arguments
    return {
        "type": "tool_use",
        "id": str(call.get("id") or new_anthropic_message_id()),
        "name": name,
        "input": parsed if isinstance(parsed, dict) else {"value": parsed},
    }


def new_anthropic_message_id() -> str:
    return f"msg_{uuid.uuid4().hex[:24]}"


def anthropic_sse_event(event_name: str, payload: dict[str, Any]) -> bytes:
    """Encode one Anthropic Messages SSE event."""
    body = json.dumps(payload, separators=(",", ":"))
    return f"event: {event_name}\ndata: {body}\n\n".encode()


def anthropic_stream_message_start(
    *,
    message_id: str,
    client_model_alias: str,
) -> bytes:
    return anthropic_sse_event(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": client_model_alias,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )


def anthropic_stream_content_block_start(*, index: int = 0) -> bytes:
    return anthropic_sse_event(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text", "text": ""},
        },
    )


def anthropic_stream_thinking_block_start(*, index: int) -> bytes:
    return anthropic_sse_event(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "thinking", "thinking": ""},
        },
    )


def anthropic_stream_tool_use_block_start(
    *,
    index: int,
    tool_id: str,
    name: str,
) -> bytes:
    return anthropic_sse_event(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {
                "type": "tool_use",
                "id": tool_id,
                "name": name,
                "input": {},
            },
        },
    )


def anthropic_stream_text_delta(text: str, *, index: int = 0) -> bytes:
    return anthropic_sse_event(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": text},
        },
    )


def anthropic_stream_thinking_delta(text: str, *, index: int) -> bytes:
    return anthropic_sse_event(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "thinking_delta", "thinking": text},
        },
    )


def anthropic_stream_input_json_delta(partial_json: str, *, index: int) -> bytes:
    return anthropic_sse_event(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": partial_json},
        },
    )


def anthropic_stream_content_block_stop(*, index: int = 0) -> bytes:
    return anthropic_sse_event(
        "content_block_stop",
        {"type": "content_block_stop", "index": index},
    )


def anthropic_stream_message_delta(
    stop_reason: str,
    *,
    chat_usage: dict[str, Any] | None = None,
    stop_sequence: str | None = None,
) -> bytes:
    usage = chat_usage_to_anthropic_usage(chat_usage or {})
    return anthropic_sse_event(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
            "usage": usage,
        },
    )


def anthropic_stream_message_stop() -> bytes:
    return anthropic_sse_event("message_stop", {"type": "message_stop"})


def anthropic_stream_ping() -> bytes:
    return anthropic_sse_event("ping", {"type": "ping"})


def anthropic_stream_error(message: str) -> bytes:
    return anthropic_sse_event(
        "error",
        {
            "type": "error",
            "error": {"type": "api_error", "message": message},
        },
    )


def openai_finish_to_anthropic_stop(finish_reason: str | None) -> str:
    if finish_reason == "length":
        return "max_tokens"
    if finish_reason == "tool_calls":
        return "tool_use"
    return "end_turn"
