"""The request that the engine receives, whatever the API of the app."""

from __future__ import annotations

from typing import Any

from orchestrator.gateway.chat_extensions import prepare_chat_upstream_body
from orchestrator.gateway.identity import Identity
from orchestrator.gateway.router import GatewayTarget
from orchestrator.gateway.services.translation_request import translation_request
from orchestrator.gateway.thinking_control import merge_chat_template_kwargs, with_thinking_limit
from orchestrator.reasoning_levels import level_for
from orchestrator.specialized_models import SpecializedModel

_SYSTEM_ROLES = ("system", "developer")
# Where each API says how much the model thinks.
_REASONING_FIELDS = ("reasoning_effort", "reasoning", "thinking", "think", "output_config")


def request_for_engine(
    target: GatewayTarget,
    chat: dict[str, Any],
    asked: dict[str, Any],
    *,
    thinking: dict[str, Any],
    include_usage: bool = True,
) -> dict[str, Any]:
    """``chat`` is the request as a chat, ``asked`` what the app sent, ``thinking`` its choice of reasoning."""
    if target.translation:
        return translation_request(target, chat, asked, include_usage=include_usage)
    special = target.special
    level = (special.reasoning if special else "") or target.reasoning_level
    request = prepare_chat_upstream_body(
        chat,
        target.upstream_model,
        force_include_usage=include_usage,
        chat_template_kwargs=thinking,
        reasoning_effort=level_for(target.reasoning_levels, level, asked),
    )
    if special:
        request = _specialized(request, special, asked)
    if target.launch_mode == "MULTIMODAL" and not target.reasoning_levels:
        request = with_thinking_limit(request, target.thinking_limit)
    if target.identity:
        request["messages"] = _presented(request.get("messages"), target.identity)
    return request


def _presented(messages: Any, identity: Identity) -> Any:
    """Who the model is comes before all the other instructions, so that they can add a character."""
    if identity.has_system_role or not isinstance(messages, list):
        return with_instructions(messages, identity.instructions)
    if messages and isinstance(messages[0], dict) and messages[0].get("role") == "user":
        return [_before(messages[0], identity.instructions), *messages[1:]]
    return messages  # With a message that this model refuses anyway.


def _specialized(request: dict[str, Any], special: SpecializedModel, asked: dict[str, Any]) -> dict[str, Any]:
    """The instructions of the user of Nadir come first. For the settings, the app wins."""
    if instructions := special.instructions:
        request["messages"] = with_instructions(request.get("messages"), instructions)
    if special.temperature is not None and request.get("temperature") is None:
        request["temperature"] = special.temperature
    if special.max_tokens and request.get("max_tokens") is None and request.get("max_completion_tokens") is None:
        request["max_tokens"] = special.max_tokens
    if special.reasoning and not _says_reasoning(asked):
        request = merge_chat_template_kwargs(request, {"enable_thinking": special.reasoning != "off"})
    return request


def with_instructions(messages: Any, instructions: str) -> Any:
    """In one message with those of the app: many models accept a single system message."""
    if not isinstance(messages, list):
        return messages  # The engine refuses it, as for any model.
    first = messages[0] if messages else None
    if not isinstance(first, dict) or first.get("role") not in _SYSTEM_ROLES:
        return [{"role": "system", "content": instructions}, *messages]
    return [_before(first, instructions), *messages[1:]]


def _before(message: dict[str, Any], instructions: str) -> dict[str, Any]:
    content = message.get("content")
    if isinstance(content, list):
        content = [{"type": "text", "text": f"{instructions}\n\n"}, *content]
    else:
        content = f"{instructions}\n\n{content}" if content else instructions
    return {**message, "content": content}


def _says_reasoning(asked: dict[str, Any]) -> bool:
    template = asked.get("chat_template_kwargs")
    return any(asked.get(field) is not None for field in _REASONING_FIELDS) or (
        isinstance(template, dict) and "enable_thinking" in template
    )
