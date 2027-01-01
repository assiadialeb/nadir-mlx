"""The request of a model made to translate: the last text, or image, and its two languages (MLX-319)."""

from __future__ import annotations

from typing import Any

from orchestrator.gateway.chat_extensions import VISION_IMAGE_CONTENT_TYPES, refuse_engine_fields
from orchestrator.gateway.protocol.request_checks import refuse, warn_ignored
from orchestrator.gateway.router import GatewayTarget
from orchestrator.translation import SOURCE, SOURCE_OPTION, TARGET, TARGET_OPTION, known_code

# The model has no use for the others, such as the tools or a format.
_KEPT = ("stream", "stream_options", "max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k", "seed", "stop")
_OPTIONS = {SOURCE: SOURCE_OPTION, TARGET: TARGET_OPTION}
_WORDS = {SOURCE: "the language of the text", TARGET: "the language to translate into"}


def translation_request(
    target: GatewayTarget, chat: dict[str, Any], asked: dict[str, Any], *, include_usage: bool
) -> dict[str, Any]:
    """Each text is translated alone: the former messages and the instructions would only slow the model down."""
    refuse_engine_fields(chat)
    for field in ("tools", "response_format"):
        if chat.get(field):
            warn_ignored(f"{field} (translation)")
    content, part = _last_content(chat.get("messages"))
    codes = {field: _code(target, field, part.get(field) or asked.get(field)) for field in (SOURCE, TARGET)}
    request = {field: chat[field] for field in _KEPT if chat.get(field) is not None}
    request |= {"model": target.upstream_model, "messages": [{"role": "user", "content": content, **codes}]}
    special = target.special
    if special and special.max_tokens and not (request.get("max_tokens") or request.get("max_completion_tokens")):
        request["max_tokens"] = special.max_tokens
    if request.get("temperature") is None:
        # The most likely word each time: a translation has nothing to invent.
        request["temperature"] = 0
    if include_usage and request.get("stream"):
        options = request.get("stream_options")
        request["stream_options"] = {**(options if isinstance(options, dict) else {}), "include_usage": True}
    return request


def _last_content(messages: Any) -> tuple[Any, dict[str, Any]]:
    """What to translate, and the part that can hold the codes."""
    said = _dicts(messages)
    content = next((message.get("content") for message in reversed(said) if message.get("role") == "user"), None)
    parts = [{"text": content}] if isinstance(content, str) else _dicts(content)
    images = [part for part in parts if part.get("type") in VISION_IMAGE_CONTENT_TYPES]
    texts = [part for part in parts if str(part.get("text") or "").strip()]
    if len(images) + bool(texts) != 1:
        raise refuse("messages", "this model translates one text, or one image, at a time.")
    if images:
        return images, images[0]
    return "\n".join(str(part["text"]) for part in texts), texts[0]


def _dicts(items: Any) -> list[dict[str, Any]]:
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def _code(target: GatewayTarget, field: str, asked: Any) -> str:
    """The language of the request, else the one of the options."""
    chosen = getattr(target.special, _OPTIONS[field], "") or getattr(target.translation, _OPTIONS[field])
    code = known_code(asked or chosen, target.translation.languages)
    if code:
        return code
    if asked:
        raise refuse(field, f"this model does not know the language '{str(asked)[:40]}'. Use a code such as en, fr or pt-BR.")
    raise refuse(field, f"choose {_WORDS[field]} in the options of '{target.alias}', or send its code, such as en or fr.")
