"""What an Anthropic request holds: each part is read, or refused by name (MLX-190)."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Callable

from orchestrator.gateway.router import GatewayRouteError

logger = logging.getLogger(__name__)

# The body fields that Nadir reads. ``metadata`` and ``cache_control`` ask nothing of the answer.
_READ_FIELDS = frozenset({
    "model", "messages", "max_tokens", "system", "temperature", "top_p", "top_k", "stop_sequences",
    "stream", "tools", "tool_choice", "thinking", "output_config", "output_format", "metadata",
    "cache_control",
})
# Done by the servers of Anthropic: without them the answer would miss what the app asked for.
_ANTHROPIC_ONLY_FIELDS = ("mcp_servers", "container")


def refuse(field: str, reason: str) -> GatewayRouteError:
    """A 400 that names the field: the errors of Anthropic have no place for it but the message."""
    return GatewayRouteError(status_code=400, code="invalid_request", message=f"{field}: {reason}", param=field)


@lru_cache(maxsize=256)
def warn_ignored(field: str) -> None:
    """Say once, in the log, that an option does nothing here."""
    logger.warning("Anthropic option without effect on a local model: %r", field[:80])


def check_body_fields(body: dict[str, Any]) -> None:
    for field in _ANTHROPIC_ONLY_FIELDS:
        if body.get(field):
            raise refuse(field, "this runs on the servers of Anthropic, a local model cannot use it.")
    for field, value in body.items():
        if field not in _READ_FIELDS and value is not None:
            warn_ignored(str(field))


def read_blocks(content: Any, field: str, *, images: bool = True) -> list[Any]:
    """The same content with only text, images, tools and reasoning. Documents become text."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        raise refuse(field, "must be a text or a list of blocks.")
    blocks: list[Any] = []
    for index, block in enumerate(content):
        blocks.extend(_read_block(block, f"{field}.{index}", images))
    return blocks


def _read_block(block: Any, field: str, images: bool) -> list[Any]:
    if isinstance(block, str):
        return [{"type": "text", "text": block}]
    kind = block.get("type") if isinstance(block, dict) else None
    reader = _READERS.get(kind) if isinstance(kind, str) else None
    if reader is None:
        raise refuse(field, f"Nadir cannot read a block of type {str(kind)[:80]!r}.")
    if kind == "image" and not images:
        raise refuse(field, "an image is only read in a message of the user or in the result of a tool.")
    return reader(block, field)


def _as_is(block: dict[str, Any], _field: str) -> list[Any]:
    return [block]


def _read_image(block: dict[str, Any], field: str) -> list[Any]:
    source = block.get("source") if isinstance(block.get("source"), dict) else {}
    kind, url = source.get("type"), source.get("url")
    if kind == "base64" and isinstance(source.get("data"), str) and source["data"]:
        return [block]
    if kind == "url" and isinstance(url, str) and url.startswith(("http://", "https://")):
        return [block]
    raise refuse(f"{field}.source", "an image must be sent as base64 data or as a web address (http or https).")


def _read_document(block: dict[str, Any], field: str) -> list[Any]:
    source = block.get("source") if isinstance(block.get("source"), dict) else {}
    kind = source.get("type")
    if kind == "text" and isinstance(source.get("data"), str):
        parts: list[Any] = [{"type": "text", "text": source["data"]}]
    elif kind == "content":
        parts = read_blocks(source.get("content"), f"{field}.source.content")
    else:
        raise refuse(f"{field}.source", "Nadir reads text documents only. Send the text of this file, or its pages as images.")
    if isinstance(block.get("citations"), dict) and block["citations"].get("enabled"):
        warn_ignored("citations")
    return _framed("document", (block.get("title"), block.get("context")), parts)


def _read_search_result(block: dict[str, Any], field: str) -> list[Any]:
    parts = read_blocks(block.get("content"), f"{field}.content")
    return _framed("search result", (block.get("title"), block.get("source")), parts)


def _framed(name: str, headings: tuple[Any, ...], parts: list[Any]) -> list[Any]:
    """Marks around a document, so that the model does not mix it with the question."""
    lines = [f"[Start of the {name}]", *(text for text in headings if isinstance(text, str) and text)]
    start, end = "\n".join(lines) + "\n", f"\n[End of the {name}]\n"
    return [{"type": "text", "text": start}, *parts, {"type": "text", "text": end}]


def _read_tool_result(block: dict[str, Any], field: str) -> list[Any]:
    content = block.get("content")
    parts = [] if content is None else read_blocks(content, f"{field}.content")
    if block.get("is_error"):
        parts = [{"type": "text", "text": "The tool failed: "}, *parts]
    return [{**block, "content": parts}]


_READERS: dict[str, Callable[[dict[str, Any], str], list[Any]]] = {
    "text": _as_is,
    "thinking": _as_is,
    # Encrypted by Anthropic: there is nothing to read, for any model.
    "redacted_thinking": lambda _block, _field: [],
    "tool_use": _as_is,
    "image": _read_image,
    "document": _read_document,
    "search_result": _read_search_result,
    "tool_result": _read_tool_result,
}


def read_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """The messages with their parts read. A message in plain text stays the same."""
    result: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            warn_ignored(f"messages.{index}")
            continue
        content = message.get("content")
        if not isinstance(content, str):
            images = message.get("role") in (None, "user")
            content = read_blocks(content, f"messages.{index}.content", images=images)
        result.append({**message, "content": content})
    return result


def read_tools(tools: Any) -> list[dict[str, Any]]:
    """The tools of the app. Those that only exist at Anthropic have no description to give."""
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise refuse("tools", "must be a list.")
    for index, tool in enumerate(tools):
        kind = tool.get("type") if isinstance(tool, dict) else "unknown"
        if kind not in (None, "custom"):
            raise refuse(
                f"tools.{index}.type",
                f"{str(kind)[:80]!r} is a tool of Anthropic, a local model does not know it. "
                "Give a tool with a name, a description and an input_schema.",
            )
        if tool.get("strict"):
            warn_ignored("tools.strict")
    return tools


def read_stop_sequences(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise refuse("stop_sequences", "must be a list of texts.")
    return [item for item in value if item]


def read_format(body: dict[str, Any]) -> dict[str, Any] | None:
    """``output_config.format``, or ``output_format`` its first name, for the engines."""
    config = body.get("output_config") if isinstance(body.get("output_config"), dict) else {}
    field = "output_config.format" if config.get("format") is not None else "output_format"
    wanted = config.get("format") if config.get("format") is not None else body.get("output_format")
    if wanted is None:
        return None
    if not isinstance(wanted, dict) or wanted.get("type") != "json_schema" or not isinstance(wanted.get("schema"), dict):
        raise refuse(field, "must have the type json_schema and a schema.")
    return {"type": "json_schema", "json_schema": {"name": "answer", "schema": wanted["schema"]}}
