"""Qualification helpers for OpenAI chat extensions relayed by Nadir Gateway."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Final

STRUCTURED_OUTPUT_TYPES: Final[frozenset[str]] = frozenset({"json_object", "json_schema"})
# They choose what the engine loads: only the options of the model do (MLX-237).
_ENGINE_FIELDS: Final[tuple[str, ...]] = (
    "adapters", "adapter_path", "draft_model", "distributed", "distributed_revision", "output_dir", "output_path",
)
VISION_IMAGE_CONTENT_TYPES: Final[frozenset[str]] = frozenset({"image_url", "input_image"})


def refuse_engine_fields(body: dict[str, Any]) -> None:
    from orchestrator.gateway.protocol.request_checks import refuse

    for field in _ENGINE_FIELDS:
        if body.get(field):
            raise refuse(field, "a request cannot choose what the engine loads. Use the options of the model.")


def prepare_chat_upstream_body(
    body: dict[str, Any],
    upstream_model: str,
    *,
    force_include_usage: bool = False,
    chat_template_kwargs: dict[str, Any] | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Clone the client payload and rewrite only the model field for mlx-lm / mlx-vlm.

    ``force_include_usage`` is for protocol façades that need token counts.
    Native ``/v1/chat/completions`` must leave the client's ``stream_options`` alone
    so mlx-lm does not emit a usage-only ``choices: []`` chunk to unaware clients
    unless gateway telemetry forces usage.

    ``chat_template_kwargs`` merges into the upstream body for mlx-lm
    (e.g. ``enable_thinking``). Explicit client ``chat_template_kwargs`` are kept
    and overridden by this mapping when keys collide.

    ``reasoning_effort`` is the level of a model that has some, already checked.
    """
    from orchestrator.gateway.thinking_control import merge_chat_template_kwargs

    from orchestrator.gateway.protocol.stable_json import stabilize_chat_tools

    refuse_engine_fields(body)
    upstream = deepcopy(body)
    for field in _ENGINE_FIELDS:
        upstream.pop(field, None)
    upstream["model"] = upstream_model
    if force_include_usage and upstream.get("stream"):
        options = upstream.get("stream_options")
        if not isinstance(options, dict):
            options = {}
        options = {**options, "include_usage": True}
        upstream["stream_options"] = options
    # Drop client-only control fields that mlx-lm does not understand as top-level.
    upstream.pop("reasoning_effort", None)
    if reasoning_effort:
        upstream["reasoning_effort"] = reasoning_effort
    if "tools" in upstream:
        upstream["tools"] = stabilize_chat_tools(upstream.get("tools"))
    if chat_template_kwargs:
        upstream = merge_chat_template_kwargs(upstream, chat_template_kwargs)
    return upstream


def iter_message_content_parts(messages: Any) -> list[dict[str, Any]]:
    """Return OpenAI-style content parts from chat messages."""
    parts: list[dict[str, Any]] = []
    if not isinstance(messages, list):
        return parts
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict):
                parts.append(part)
    return parts


def has_vision_content(messages: Any) -> bool:
    """Return True when messages include image content blocks."""
    return count_vision_images(messages) > 0


def count_vision_images(messages: Any) -> int:
    """Count image_url / input_image blocks in multimodal messages."""
    count = 0
    for part in iter_message_content_parts(messages):
        part_type = part.get("type")
        if isinstance(part_type, str) and part_type in VISION_IMAGE_CONTENT_TYPES:
            count += 1
    return count


def has_tool_definitions(body: dict[str, Any]) -> bool:
    """Return True when the client sent a non-empty tools array."""
    tools = body.get("tools")
    return isinstance(tools, list) and len(tools) > 0


def structured_output_type(body: dict[str, Any]) -> str | None:
    """Return json_object/json_schema when response_format requests structured output."""
    response_format = body.get("response_format")
    if not isinstance(response_format, dict):
        return None
    mode = response_format.get("type")
    if not isinstance(mode, str):
        return None
    normalized = mode.strip().lower()
    if normalized in STRUCTURED_OUTPUT_TYPES:
        return normalized
    return None
