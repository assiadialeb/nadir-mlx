"""Stateless OpenAI Responses API ↔ Chat Completions translation."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from orchestrator.gateway.protocol.request_checks import refuse, warn_ignored
from orchestrator.gateway.protocol.responses_input import (
    input_items_to_messages,
    read_response_tools,
    read_tool_choice,
)
from orchestrator.gateway.protocol.stable_json import stable_tool_arguments, stabilize_chat_tools
from orchestrator.gateway.router import GatewayRouteError

# Fields that Nadir cannot follow, with the values that ask for nothing. null never asks for anything.
UNSUPPORTED_RESPONSE_FIELDS: dict[str, tuple[object, ...]] = {
    "background": (False,),
    "conversation": (),
    "max_tool_calls": (),
    "previous_response_id": (),
    "prompt": (),
    "truncation": ("disabled",),
}

PASSTHROUGH_CHAT_FIELDS = frozenset(
    {
        "temperature",
        "top_p",
        "stream",
        "user",
        "metadata",
        "stop",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
    }
)


_READ_FIELDS = PASSTHROUGH_CHAT_FIELDS | UNSUPPORTED_RESPONSE_FIELDS.keys() | {
    "model", "input", "instructions", "max_output_tokens", "text", "tools", "tool_choice", "reasoning",
    "reasoning_effort",
}
# What an app can send without a loss: the usual value, or something that the answer does not show.
_NEUTRAL_VALUES: dict[str, object] = {"store": False, "parallel_tool_calls": True, "service_tier": "auto"}


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def responses_request_to_chat(body: dict[str, Any]) -> dict[str, Any]:
    """Translate a Responses create body into a chat.completions body."""
    _reject_unsupported_responses_fields(body)
    model = _require_responses_model(body)
    chat: dict[str, Any] = {
        "model": model,
        "messages": _input_to_messages(body.get("input"), body.get("instructions")),
    }
    _copy_responses_sampling_fields(chat, body)
    _copy_responses_tools(chat, body)
    for key in PASSTHROUGH_CHAT_FIELDS:
        if key in body:
            chat[key] = body[key]
    for key, value in body.items():
        if key not in _READ_FIELDS and value is not None and value != _NEUTRAL_VALUES.get(key):
            warn_ignored(str(key))
    return chat


def custom_tool_names(body: dict[str, Any]) -> frozenset[str]:
    """The tools of the request that take a free text: their calls have another shape."""
    return read_response_tools(body.get("tools"))[1]


def _reject_unsupported_responses_fields(body: dict[str, Any]) -> None:
    unsupported = [
        field
        for field, neutral in UNSUPPORTED_RESPONSE_FIELDS.items()
        if body.get(field) is not None and body[field] not in neutral
    ]
    if not unsupported:
        return
    raise GatewayRouteError(
        status_code=400,
        code="invalid_request",
        message=f"Nadir cannot follow these fields of the Responses API: {', '.join(unsupported)}. Remove them.",
        param=unsupported[0],
    )


def _require_responses_model(body: dict[str, Any]) -> str:
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise GatewayRouteError(
            status_code=400,
            code="invalid_model",
            message="The model field is required.",
            param="model",
        )
    return model.strip()


def _copy_responses_sampling_fields(chat: dict[str, Any], body: dict[str, Any]) -> None:
    max_output_tokens = body.get("max_output_tokens")
    if max_output_tokens is not None:
        chat["max_tokens"] = max_output_tokens
    text = body.get("text")
    if not isinstance(text, dict):
        return
    if text.get("verbosity"):
        warn_ignored("text.verbosity")
    fmt = text.get("format")
    if fmt is None or fmt == {"type": "text"}:
        return
    if not isinstance(fmt, dict) or fmt.get("type") not in ("json_object", "json_schema"):
        raise refuse("text.format", "must have the type text, json_object or json_schema.")
    chat["response_format"] = _responses_format_to_chat(fmt)


def _copy_responses_tools(chat: dict[str, Any], body: dict[str, Any]) -> None:
    tools, _custom = read_response_tools(body.get("tools"))
    if body.get("tool_choice") is not None:
        chat["tool_choice"], tools = read_tool_choice(body["tool_choice"], tools)
    if tools:
        chat["tools"] = stabilize_chat_tools(tools)


def _responses_format_to_chat(fmt: dict[str, Any]) -> dict[str, Any]:
    """Map Responses ``text.format`` into Chat Completions ``response_format``."""
    if fmt.get("type") != "json_schema":
        return fmt
    if isinstance(fmt.get("json_schema"), dict):
        return fmt
    return {
        "type": "json_schema",
        "json_schema": {
            "name": fmt.get("name") or "response",
            "schema": fmt.get("schema") if isinstance(fmt.get("schema"), dict) else {},
            "strict": fmt.get("strict"),
        },
    }


def _input_to_messages(input_value: Any, instructions: Any) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if instructions is not None and not isinstance(instructions, str):
        raise refuse("instructions", "must be a text.")
    if instructions and instructions.strip():
        messages.append({"role": "system", "content": instructions})

    if input_value is None:
        raise GatewayRouteError(
            status_code=400,
            code="invalid_request",
            message="The input field is required.",
            param="input",
        )
    if isinstance(input_value, str):
        messages.append({"role": "user", "content": input_value})
        return messages
    if not isinstance(input_value, list):
        raise GatewayRouteError(
            status_code=400,
            code="invalid_request",
            message="input must be a string or an array of messages.",
            param="input",
        )

    messages.extend(input_items_to_messages(input_value))
    _ensure_non_system_message(messages)
    return messages


def _ensure_non_system_message(messages: list[dict[str, Any]]) -> None:
    if any(msg.get("role") != "system" for msg in messages):
        return
    raise GatewayRouteError(
        status_code=400,
        code="invalid_request",
        message="input must include at least one user/assistant/tool message.",
        param="input",
    )


def chat_completion_to_response(
    chat_payload: dict[str, Any],
    *,
    client_model_alias: str,
    custom_tools: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Translate a chat.completion JSON body into a Responses object."""
    message_id = _new_id("msg")
    response_id = str(chat_payload.get("id") or _new_id("resp")).replace(
        "chatcmpl-",
        "resp_",
        1,
    )
    created = int(chat_payload.get("created") or time.time())
    usage = chat_payload.get("usage") if isinstance(chat_payload.get("usage"), dict) else {}
    ending = response_ending(_finish_reason(chat_payload))
    output = _output_items_from_chat(
        chat_payload, message_id=message_id, custom_tools=custom_tools, status=ending["status"],
    )
    return {
        "id": response_id,
        "object": "response",
        "created_at": created,
        **ending,
        "model": client_model_alias,
        "output": output,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
    }


def _finish_reason(chat_payload: dict[str, Any]) -> Any:
    choices = chat_payload.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else None
    return first.get("finish_reason") if isinstance(first, dict) else None


def response_ending(finish_reason: Any) -> dict[str, Any]:
    """A cut answer is not ``completed``: the app would take it for the whole answer."""
    if finish_reason == "length":
        return {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
    return {"status": "completed"}


def tool_call_item(
    item_id: str, call: dict[str, Any], custom_tools: frozenset[str], status: str = "completed",
) -> dict[str, Any]:
    """One tool call of the model, in the shape of its tool."""
    name, arguments = call["function"]["name"], call["function"]["arguments"]
    if name in custom_tools:
        return {
            "id": item_id, "type": "custom_tool_call", "call_id": call["id"], "name": name,
            "input": _custom_input(arguments), "status": status,
        }
    return {
        "id": item_id, "type": "function_call", "call_id": call["id"], "name": name,
        "arguments": arguments, "status": status,
    }


def _custom_input(arguments: str) -> str:
    """The free text of the call. A model that did not follow the shape gives what it wrote."""
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return arguments
    text = parsed.get("input") if isinstance(parsed, dict) else None
    return text if isinstance(text, str) else arguments


def _output_items_from_chat(
    chat_payload: dict[str, Any], *, message_id: str, custom_tools: frozenset[str], status: str,
) -> list[dict[str, Any]]:
    choices = chat_payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return [_text_message_item(message_id, "")]
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return [_text_message_item(message_id, _assistant_text_from_chat(chat_payload))]

    items: list[dict[str, Any]] = []
    items.extend(_reasoning_output_items(message, message_id=message_id))
    items.extend(_tool_call_output_items(message, custom_tools, status))
    text = message.get("content")
    if isinstance(text, str) and text:
        items.append(_text_message_item(message_id, text, status))
    elif not items:
        items.append(_text_message_item(message_id, _assistant_text_from_chat(chat_payload), status))
    return items


def _reasoning_output_items(message: dict[str, Any], *, message_id: str) -> list[dict[str, Any]]:
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning:
        return []
    reasoning_id = (
        f"rs_{message_id[4:]}" if message_id.startswith("msg_") else _new_id("rs")
    )
    return [
        {
            "id": reasoning_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": reasoning}],
        }
    ]


def _tool_call_output_items(
    message: dict[str, Any], custom_tools: frozenset[str], status: str,
) -> list[dict[str, Any]]:
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        return []
    items: list[dict[str, Any]] = []
    for call in tool_calls:
        converted = _tool_call_to_item(call, custom_tools, status)
        if converted is not None:
            items.append(converted)
    return items


def _tool_call_to_item(call: Any, custom_tools: frozenset[str], status: str) -> dict[str, Any] | None:
    if not isinstance(call, dict):
        return None
    function = call.get("function") if isinstance(call.get("function"), dict) else {}
    name = function.get("name")
    if not isinstance(name, str) or not name:
        return None
    call_id = str(call.get("id") or _new_id("call"))
    arguments = stable_tool_arguments(function.get("arguments"))
    return tool_call_item(
        call_id, {"id": call_id, "function": {"name": name, "arguments": arguments}}, custom_tools, status,
    )


def _text_message_item(message_id: str, text: str, status: str = "completed") -> dict[str, Any]:
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "status": status,
        "content": [{"type": "output_text", "text": text}],
    }


def _assistant_text_from_chat(chat_payload: dict[str, Any]) -> str:
    choices = chat_payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        return content if isinstance(content, str) else ""
    text = first.get("text")
    return text if isinstance(text, str) else ""


def build_response_stream_events(
    *,
    client_model_alias: str,
    response_id: str,
    output_index: int = 0,
) -> dict[str, Any]:
    """Return shared ids used while translating chat SSE into Responses events."""
    return {
        "response_id": response_id,
        "message_id": _new_id("msg"),
        "model": client_model_alias,
        "output_index": output_index,
        "created_at": int(time.time()),
        "sequence_number": 0,
        "text": "",
        "failed": False,
        "error_message": "",
        "usage": {},
    }


def next_sequence(meta: dict[str, Any]) -> int:
    meta["sequence_number"] = int(meta.get("sequence_number") or 0) + 1
    return int(meta["sequence_number"])
