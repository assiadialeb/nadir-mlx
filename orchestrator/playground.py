"""The Playground: its models, and the chat, through the gateway (MLX-170).

The page never talks to the gateway: it would need the key of the user.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx

from orchestrator.batch_services import local_gateway_url
from orchestrator.conversation_summary import summary_message
from orchestrator.gateway_client_auth import gateway_auth_headers
from orchestrator.gateway.protocol.chat_sse import ToolCallAccumulator
from orchestrator.lifecycle_selectors import is_on_demand_lifecycle
from orchestrator.model_utils import instance_reads_images
from orchestrator.models import InferenceInstance
from orchestrator.playground_tools import (
    MOST_CALLS,
    after_failures,
    chosen_servers,
    describe_call,
    tools_notice,
    tools_request,
    usable_tools,
    uses_tools,
)
from orchestrator.skills import context_tokens, skills_text
from orchestrator.specialized_models import SpecializedModel, find_specialized, specialized_models
from orchestrator.translation import instance_languages, menu_of
from orchestrator.ui_selectors import shown_mode
from orchestrator.voice_options import has_described_voice, voices_beside_kokoro, voices_of

# Kinds of models, in the order of the menu.
MODES = ("TEXT", "MULTIMODAL", "IMAGE", "TTS", "STT")
MAX_TOKENS_LIMIT = 131_072
MOST_IMAGES = 30  # The pages of a PDF: about 35 seconds to read on a recent Mac.
_LONGEST_ANSWER = 2048
# A picture sent by the page itself: an address would make the model fetch it.
_IMAGE = re.compile(r"data:image/(?:png|jpeg|webp);base64,[A-Za-z0-9+/]+={0,2}")
# A long question can take minutes to read: only the connection has a limit.
_TIMEOUT = httpx.Timeout(None, connect=5.0)
_REASONS = {
    "invalid_api_key": "Nadir refused its own key. Create a new one in Settings.",
    "model_not_found": "This model is no longer there. Choose another one.",
    "model_unavailable": "This model is off, or still starting. Look at it in Models, then try again.",
    "upstream_queue_timeout": "The model is busy with other requests. Try again in a moment.",
    "gateway_timeout": "The model took too long to answer. Try a shorter message.",
    "bad_gateway": "The model stopped before the end of its answer. Its log, in Models, tells why.",
    "payload_too_large": "This conversation is too large. Start a new one, or use fewer images.",
}
CUT = _REASONS["bad_gateway"]
# The gateway gives no code when an answer breaks on the way.
_REASONS["gateway_error"] = CUT
# The code of the gateway when a protection rule refuses.
_BLOCKED = "protection_blocked"
_UNEXPECTED = "The page sent an unexpected message. Reload it."
# The start of the line that dates a message.
NOW = "[It is now "
# Of the browser, such as Europe/Paris.
_ZONE = re.compile(r"[A-Za-z0-9_+/-]{0,40}")
# A speed over a few words means nothing.
_FEWEST_TOKENS = 10
UNREACHABLE = "Nadir cannot reach its models. Restart it in Settings, then try again."


def can_try(instance: InferenceInstance) -> bool:
    """A model that answers now, or that wakes up when it is asked. Not one that did not start."""
    if instance.launch_mode not in MODES:
        return False
    here = [] if instance.mac_id else [instance]
    return any(map(_can_answer, [*here, *instance.engines_of_helpers()]))


def _can_answer(instance: InferenceInstance) -> bool:
    return instance.status == "RUNNING" or is_asleep(instance) or is_waking(instance)


def is_asleep(instance: InferenceInstance) -> bool:
    return instance.status == "STOPPED" and is_on_demand_lifecycle(instance.server_config)


def is_waking(instance: InferenceInstance) -> bool:
    """The gateway keeps a message until the model is ready."""
    return instance.status == "LOADING" and is_on_demand_lifecycle(instance.server_config)


def playground_models() -> list[dict[str, Any]]:
    """Models of the menu: by kind, then by name."""
    instances = InferenceInstance.named().filter(launch_mode__in=MODES).order_by("model_name", "port")
    return [
        choice
        for instance in sorted(instances, key=_place_in_menu)
        if can_try(instance)
        for choice in _choices(instance)
    ]


def _place_in_menu(instance: InferenceInstance) -> tuple[int, bool]:
    return MODES.index(instance.launch_mode), bool(instance_languages(instance))


def _choices(instance: InferenceInstance) -> list[dict[str, Any]]:
    """The model, then each of its specialized names."""
    languages, sees_images = instance_languages(instance), instance_reads_images(instance)
    model = {
        "id": instance.pk,
        "key": str(instance.pk),
        "name": instance.model_name,
        # Two Macs can have different files under one name.
        "folder": f"mac-{instance.pk}" if instance.mac_id else instance.model_name,
        "mode": shown_mode(instance.launch_mode, reads_images=sees_images, translates=bool(languages)),
        "sees_images": sees_images,
        "languages": menu_of(languages),
        "is_asleep": is_asleep(instance),
        "is_waking": is_waking(instance),
        "limit": context_tokens(instance),
        "can_use_tools": instance.launch_mode in ("TEXT", "MULTIMODAL") and uses_tools(instance),
        "voices": voices_of(instance) if instance.launch_mode == "TTS" else None,
        "added_voices": voices_beside_kokoro(instance),
        "is_described": instance.launch_mode == "TTS" and has_described_voice(instance),
    }
    return [model, *(
        {**model, "key": f"{instance.pk}:{special.name}", "name": special.name}
        for special in specialized_models(instance.server_config)
    )]


# --- The question ---


def chat_request(data: dict[str, Any], instance: InferenceInstance) -> dict[str, Any]:
    """The request for the gateway, from what the page sent.

    Raises:
        ValueError: with a message for the user.
    """
    servers = chosen_servers(data, instance)
    items = data.get("messages")
    if not isinstance(items, list) or not items:
        raise ValueError("Write a message first.")
    items, failing = after_failures(items)
    messages = api_messages(
        items,
        sees_images=instance_reads_images(instance),
        knows_tools=uses_tools(instance),
    )
    # At the limit, the model has to answer with what it has.
    has_tools = bool(servers) and calls_left(messages) > 0
    tools = [tool for tool in tools_request(servers) if tool["function"]["name"] not in failing] if has_tools else []
    system = "\n\n".join(filter(None, [
        str(data.get("system") or "").strip(),
        skills_text(data.get("skills") or []),
        tools_notice(instance, servers) if servers else "",
    ]))
    if system:
        messages.insert(0, {"role": "system", "content": system})
    special = chosen_special(data, instance)
    request: dict[str, Any] = {
        "model": special.name if special else model_alias(instance),
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    longest = number_between(data.get("max_tokens"), "The maximum length", 1, MAX_TOKENS_LIMIT)
    if longest or not (special and special.max_tokens):
        request["max_tokens"] = int(longest or _longest_answer(instance))
    temperature = number_between(data.get("temperature"), "The temperature", 0, 2)
    if temperature is not None:
        request["temperature"] = temperature
    if tools:
        request["tools"] = tools
    return request


def _longest_answer(instance: InferenceInstance) -> int:
    """When the user does not choose. The engine refuses a question that does not leave this room in its limit."""
    limit = context_tokens(instance)
    return min(_LONGEST_ANSWER, max(1, limit // 4)) if limit else _LONGEST_ANSWER


def calls_left(messages: list[dict[str, Any]]) -> int:
    """How many tools the model can still use before the next message of the user."""
    used = 0
    for message in reversed(messages):
        if message["role"] == "user":
            break
        used += message["role"] == "tool"
    return MOST_CALLS - used


def model_alias(instance: InferenceInstance) -> str:
    """The name that the gateway knows."""
    return (instance.server_config or {}).get("model_id") or instance.model_name


def chosen_special(data: dict[str, Any], instance: InferenceInstance) -> SpecializedModel | None:
    """The specialized model of the conversation, if it uses one."""
    name = data.get("special")
    if not name:
        return None
    special = find_specialized(instance.server_config, str(name))
    if special is None:
        raise ValueError(_REASONS["model_not_found"])
    return special


def chosen_model(data: Any) -> InferenceInstance:
    """The model that the page asks.

    Raises:
        ValueError: with a message for the user.
    """
    if not isinstance(data, dict):
        raise ValueError(_UNEXPECTED)
    model_id = data.get("model")
    if isinstance(model_id, int) and not isinstance(model_id, bool):
        instance = InferenceInstance.named().filter(pk=model_id, launch_mode__in=MODES).first()
        if instance is not None:
            return instance
    raise ValueError(_REASONS["model_not_found"])


def number_between(value: Any, name: str, lowest: float, highest: float) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lowest <= value <= highest:
        raise ValueError(f"{name} must be a number from {lowest} to {highest}.")
    return value


def api_messages(items: list[Any], *, sees_images: bool, knows_tools: bool) -> list[dict[str, Any]]:
    """Messages in the format of the API. Pictures are left out for a model that cannot see."""
    messages: list[dict[str, Any]] = []
    for item in items:
        _add_message(messages, item, knows_tools=knows_tools)
    if sum(part["type"] == "image_url" for message in messages for part in _parts(message)) > MOST_IMAGES:
        raise ValueError(f"A conversation can hold {MOST_IMAGES} images. Start a new one.")
    for message in messages:
        if not isinstance(message["content"], str):
            message["content"] = _content(message["content"], sees_images=sees_images)
    return messages


def _add_message(messages: list[dict[str, Any]], item: Any, *, knows_tools: bool) -> None:
    is_result = isinstance(item, dict) and item.get("role") == "tool"
    if is_result or (isinstance(item, dict) and item.get("calls")):
        if knows_tools:
            messages.append(_tool_message(item))
            return
        if is_result:
            return
    role, parts = _message_parts(item)
    # Two in a row, after an error or a stop: many models refuse that.
    if messages and messages[-1]["role"] == role and "tool_calls" not in messages[-1]:
        messages[-1]["content"] += parts
    else:
        messages.append({"role": role, "content": parts})


def _parts(message: dict[str, Any]) -> list[dict[str, Any]]:
    return message["content"] if isinstance(message["content"], list) else []


def _tool_message(item: dict[str, Any]) -> dict[str, Any]:
    """What the model asked for, or what a tool gave."""
    text = str(item.get("text") or "")
    try:
        if item["role"] == "tool":
            return {"role": "tool", "tool_call_id": str(item["id"]), "name": str(item["name"]), "content": text}
        calls = [
            {"id": str(call["id"]), "type": "function", "function": {
                "name": str(call["name"]), "arguments": _readable(call["arguments"]),
            }}
            for call in item["calls"]
        ]
    except (KeyError, TypeError) as error:
        raise ValueError(_UNEXPECTED) from error
    return {"role": "assistant", "content": text, "tool_calls": calls}


def _readable(arguments: Any) -> str:
    """The servers refuse a conversation with values that are not JSON."""
    try:
        return arguments if isinstance(json.loads(arguments), dict) else "{}"
    except (TypeError, ValueError):
        return "{}"


def _message_parts(item: Any) -> tuple[str, list[dict[str, Any]]]:
    if isinstance(item, dict) and item.get("role") == "summary":
        return "user", [{"type": "text", "text": summary_message(str(item.get("text") or ""))["content"]}]
    if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
        raise ValueError(_UNEXPECTED)
    images = item.get("images") or []
    if not isinstance(images, list) or not all(
        isinstance(image, str) and _IMAGE.fullmatch(image) for image in images
    ):
        raise ValueError("This image cannot be used. Choose a PNG, JPEG or WebP file.")
    parts: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": image}} for image in images]
    text = "\n\n".join(filter(None, [_sent_at(item), str(item.get("text") or "")]))
    if text:
        parts.append({"type": "text", "text": text})
    return item["role"], parts


def _sent_at(item: dict[str, Any]) -> str:
    """When the user wrote a message. Kept with it: the start of the conversation never changes, and is not read again."""
    if item["role"] != "user" or not item.get("at"):
        return ""
    zone = str(item.get("zone") or "")
    try:
        written = datetime.fromisoformat(str(item["at"]))
    except ValueError:
        raise ValueError(_UNEXPECTED) from None
    if not _ZONE.fullmatch(zone):
        raise ValueError(_UNEXPECTED)
    return f"{NOW}{written:%A} {written.day} {written:%B %Y, %H:%M}{f' ({zone})' if zone else ''}]"


def _content(parts: list[dict[str, Any]], *, sees_images: bool) -> str | list[dict[str, Any]]:
    if sees_images and any(part["type"] == "image_url" for part in parts):
        return parts
    return "\n\n".join(part["text"] for part in parts if part["type"] == "text")


# --- The answer ---


@dataclass
class _Measure:
    """When the words of an answer came."""

    asked_at: float
    first_at: float | None = None
    last_at: float | None = None

    def mark(self) -> None:
        self.last_at = time.perf_counter()
        self.first_at = self.first_at or self.last_at

    def summary(self, usage: dict[str, Any]) -> dict[str, Any]:
        """Unknown values are left out."""
        tokens = usage.get("completion_tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        summary = {"tokens": tokens, "prompt_tokens": usage.get("prompt_tokens"), "reused_tokens": cached}
        # Only there when the model has a price.
        summary |= {"cost": usage.get("cost"), "currency": usage.get("currency")}
        if self.first_at is not None and self.last_at is not None:
            summary["first_token_ms"] = round((self.first_at - self.asked_at) * 1000)
            writing = self.last_at - self.first_at
            if tokens and tokens >= _FEWEST_TOKENS and writing > 0:
                summary["tokens_per_second"] = round((tokens - 1) / writing, 1)
        return {name: value for name, value in summary.items() if value is not None}


def stream_answer(request: dict[str, Any], servers: Iterable[str] = ()) -> Iterator[dict[str, Any]]:
    """What happens, as it happens: ``text``, ``thought``, then ``done`` or ``error``.

    An empty event only keeps the link with the page: it fails once the user stopped.
    """
    measure = _Measure(asked_at=time.perf_counter())
    try:
        # The key stays on this Mac: no proxy taken from the environment.
        with (
            httpx.Client(timeout=_TIMEOUT, trust_env=False) as client,
            client.stream("POST", local_gateway_url("/v1/chat/completions"), json=request, headers=gateway_auth_headers()) as answer,
        ):
            if answer.is_error:
                answer.read()
                yield refused_question(answer)
                return
            for event in _events(answer.iter_lines(), measure):
                yield _with_calls(event, request, list(servers)) if "calls" in event else event
    except httpx.ConnectError:
        yield {"error": UNREACHABLE}
    except httpx.HTTPError:
        yield {"error": CUT}


def _with_calls(event: dict[str, Any], request: dict[str, Any], servers: list[str]) -> dict[str, Any]:
    """What the model asks, as the page shows it, up to the limit."""
    left = max(calls_left(request["messages"]), 0)
    calls = event["calls"][:left]
    if not calls:
        return {"done": event["done"]}
    usable = usable_tools(servers)
    offered = {tool["function"]["name"] for tool in request.get("tools", [])}
    # After the last one, the page asks the user: without its tools, a model writes its request as a text.
    shown = [describe_call(call, usable) for call in calls]
    for call in shown:
        # A model can still ask for a tool that failed too often: it saw it before.
        if call["name"] in usable and call["name"] not in offered:
            call["is_off"] = True
    return {**event, "calls": shown, "is_last": len(calls) == left}


def _events(lines: Iterable[str], measure: _Measure) -> Iterator[dict[str, Any]]:
    usage: dict[str, Any] = {}
    finish = None
    calls = ToolCallAccumulator()
    for line in lines:
        chunk = _chunk(line)
        if chunk is None:
            yield {}
            continue
        if chunk.get("error"):
            yield {"error": _reason(chunk["error"])}
            return
        usage = chunk.get("usage") or usage
        choice = (chunk.get("choices") or [{}])[0]
        finish = choice.get("finish_reason") or finish
        delta = choice.get("delta") or {}
        calls.ingest(delta.get("tool_calls") or [])
        piece = _piece(delta)
        if piece:
            measure.mark()
            yield piece
    if finish is None:
        yield {"error": CUT}
        return
    done = {**measure.summary(usage), "is_cut": finish == "length"}
    asked = calls.completed_calls()
    yield {"done": done, "calls": asked} if asked else {"done": done}


def _chunk(line: str) -> dict[str, Any] | None:
    """The JSON of a line, or None for a comment, an empty line and the end mark."""
    if not line.startswith("data:"):
        return None
    try:
        chunk = json.loads(line.removeprefix("data:"))
    except ValueError:
        return None
    return chunk if isinstance(chunk, dict) else None


def _piece(delta: dict[str, Any]) -> dict[str, str]:
    piece = {"text": delta.get("content"), "thought": delta.get("reasoning_content") or delta.get("reasoning")}
    return {name: value for name, value in piece.items() if value}


def refused_question(answer: httpx.Response) -> dict[str, Any]:
    """The event of a refusal. A question blocked by a rule would block the next ones: the page takes it out."""
    error = _error_of(answer)
    is_blocked = isinstance(error, dict) and error.get("code") == _BLOCKED
    return {"error": _reason(error), **({"is_blocked": True} if is_blocked else {})}


def refusal(answer: httpx.Response) -> str:
    """The reason of a refusal, in plain words."""
    return _reason(_error_of(answer))


def _error_of(answer: httpx.Response) -> Any:
    try:
        # The servers of Nadir answer with "detail".
        body = answer.json()
        error = body.get("error") or body.get("detail")
    except (ValueError, AttributeError):
        error = None
    return error or {"message": f"code {answer.status_code}"}


def _reason(error: Any) -> str:
    details = error if isinstance(error, dict) else {"message": error}
    if details.get("code") == _BLOCKED:
        return str(details.get("message"))
    known = _REASONS.get(str(details.get("code") or details.get("type")))
    return known or f"The model refused this message: {str(details.get('message') or 'no reason given')[:300]}"
