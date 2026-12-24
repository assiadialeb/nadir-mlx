"""What a Responses request holds: each part is read, or refused by name (MLX-190)."""

from __future__ import annotations

import base64
from typing import Any

from orchestrator.gateway.protocol.request_checks import refuse, warn_ignored
from orchestrator.gateway.protocol.stable_json import stable_json_dumps, stable_tool_arguments

_TEXT_PARTS = frozenset({"input_text", "output_text", "text", "summary_text", "reasoning_text"})
# Extras that OpenAI runs itself. Many apps always add them: with other tools, the model does without.
_OPTIONAL_HOSTED_TOOLS = ("web_search", "image_generation")


def input_items_to_messages(items: list[Any]) -> list[dict[str, Any]]:
    """The conversation, in the order that the engines expect."""
    reader = _ItemReader()
    for index, item in enumerate(items):
        if isinstance(item, dict):
            reader.read(item, f"input.{index}")
        else:
            warn_ignored(f"input.{index}")
    reader.end_of_calls()
    reader.end_of_results()
    return reader.messages


class _ItemReader:
    """Items come one by one, and the engines want calls together, then their results together."""

    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self._calls: list[dict[str, Any]] = []
        self._images: list[dict[str, Any]] = []
        self._reasoning = ""

    def read(self, item: dict[str, Any], field: str) -> None:
        kind = item.get("type")
        if kind == "reasoning":
            self.end_of_calls()
            self._reasoning = _reasoning_text(item)
        elif kind in ("function_call", "custom_tool_call"):
            self.end_of_results()
            self._calls.append(_tool_call(item, field))
        elif kind in ("function_call_output", "custom_tool_call_output"):
            self.end_of_calls()
            self._read_result(item, field)
        elif "role" in item and kind in (None, "message"):
            self.end_of_calls()
            self._read_message(item, field)
        else:
            raise refuse(field, f"Nadir cannot read an item of type {str(kind)[:80]!r}.")

    def _read_message(self, item: dict[str, Any], field: str) -> None:
        role = str(item.get("role") or "user")
        role = "system" if role == "developer" else role
        content = read_content(item.get("content"), f"{field}.content")
        if role == "user" and self._images:
            parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
            content, self._images = [*self._images, *parts], []
        self.end_of_results()
        self._add({"role": role, "content": content})

    def _read_result(self, item: dict[str, Any], field: str) -> None:
        call_id, output = str(item.get("call_id") or ""), item.get("output")
        if isinstance(output, list):
            content = read_content(output, f"{field}.output")
        else:
            content = output if isinstance(output, str) else stable_json_dumps(output) if output is not None else ""
        if isinstance(content, list):
            # The engines only read the images of the user.
            images = [part for part in content if part["type"] != "text"]
            self._images.extend([{"type": "text", "text": f"Images of the tool result {call_id}:"}, *images])
            text = "".join(part["text"] for part in content if part["type"] == "text")
            content = text or "The result is in the images of the next message."
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": content})

    def _add(self, message: dict[str, Any]) -> None:
        if message["role"] == "assistant" and self._reasoning:
            message["reasoning_content"] = self._reasoning
        self._reasoning = ""
        self.messages.append(message)

    def end_of_calls(self) -> None:
        if self._calls:
            calls, self._calls = self._calls, []
            self._add({"role": "assistant", "content": None, "tool_calls": calls})

    def end_of_results(self) -> None:
        if self._images:
            images, self._images = self._images, []
            self.messages.append({"role": "user", "content": images})


def _reasoning_text(item: dict[str, Any]) -> str:
    parts = [*(item.get("summary") or []), *(item.get("content") or [])]
    return "".join(str(part.get("text") or "") for part in parts if isinstance(part, dict))


def _tool_call(item: dict[str, Any], field: str) -> dict[str, Any]:
    name = item.get("name")
    if not isinstance(name, str) or not name:
        raise refuse(f"{field}.name", "a tool call must have the name of its tool.")
    if item["type"] == "custom_tool_call":
        arguments = stable_json_dumps({"input": str(item.get("input") or "")})
    else:
        arguments = stable_tool_arguments(item.get("arguments"))
    call_id = str(item.get("call_id") or item.get("id") or f"call_{field}")
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def read_content(content: Any, field: str) -> str | list[dict[str, Any]]:
    """A text alone, or a list of parts when there is something else than text."""
    if content is None or isinstance(content, str):
        return content or ""
    if not isinstance(content, list):
        raise refuse(field, "must be a text or a list of parts.")
    parts = [_read_part(part, f"{field}.{index}") for index, part in enumerate(content)]
    if all(part["type"] == "text" for part in parts):
        return "".join(part["text"] for part in parts)
    return parts


def _read_part(part: Any, field: str) -> dict[str, Any]:
    if isinstance(part, str):
        return {"type": "text", "text": part}
    kind = part.get("type") if isinstance(part, dict) else None
    if kind in _TEXT_PARTS and "text" in part:
        return {"type": "text", "text": str(part["text"])}
    if kind == "refusal":
        return {"type": "text", "text": str(part.get("refusal") or "")}
    if kind in ("input_image", "image_url"):
        return _read_image(part, field)
    if kind == "input_file":
        return {"type": "text", "text": _read_file(part, field)}
    if kind == "input_audio":
        return part
    raise refuse(field, f"Nadir cannot read a part of type {str(kind)[:80]!r}.")


def _read_image(part: dict[str, Any], field: str) -> dict[str, Any]:
    image = part.get("image_url")
    if isinstance(image, str) and image:
        return {"type": "image_url", "image_url": {"url": image}}
    if isinstance(image, dict) and image.get("url"):
        return {"type": "image_url", "image_url": image}
    raise refuse(f"{field}.image_url", "an image must be sent as base64 data or as a web address.")


def _read_file(part: dict[str, Any], field: str) -> str:
    head, _, data = str(part.get("file_data") or "").partition(",")
    if head.startswith("data:text/") and head.endswith(";base64"):
        try:
            text = base64.b64decode(data, validate=True).decode()
        except ValueError:
            raise refuse(f"{field}.file_data", "this text is not valid base64 in UTF-8.") from None
        name = str(part.get("filename") or "").strip()
        return f"[Start of the document]\n{name}\n{text}\n[End of the document]\n"
    raise refuse(field, "Nadir reads text files only, in file_data. Send the text of this file, or its pages as images.")


def read_response_tools(tools: Any) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """The tools for the engine, and the names of those that take a free text."""
    if tools is None:
        return [], frozenset()
    if not isinstance(tools, list):
        raise refuse("tools", "must be a list.")
    chat_tools: list[dict[str, Any]] = []
    custom: set[str] = set()
    hosted: list[str] = []
    for index, tool in enumerate(tools):
        kind = tool.get("type", "function") if isinstance(tool, dict) else None
        if isinstance(kind, str) and kind.startswith(_OPTIONAL_HOSTED_TOOLS):
            hosted.append(f"tools.{index}.type")
            warn_ignored(f"tools: {kind}")
        elif kind == "custom":
            chat_tools.append(_custom_tool(tool, f"tools.{index}"))
            custom.add(tool["name"])
        elif kind == "function":
            chat_tools.append(_function_tool(tool, f"tools.{index}"))
        else:
            raise refuse(f"tools.{index}.type", f"{str(kind)[:80]!r} only exists at OpenAI, a local model cannot use it.")
    if hosted and not chat_tools:
        raise refuse(hosted[0], "this tool only exists at OpenAI, and the request has no other one.")
    return chat_tools, frozenset(custom)


def _function_tool(tool: dict[str, Any], field: str) -> dict[str, Any]:
    function = tool["function"] if isinstance(tool.get("function"), dict) else tool
    if not isinstance(function.get("name"), str) or not function["name"]:
        raise refuse(f"{field}.name", "a tool must have a name.")
    if function is not tool:
        return {**tool, "function": dict(function)}
    parameters = tool.get("parameters") if isinstance(tool.get("parameters"), dict) else {}
    return _described(tool["name"], str(tool.get("description") or ""), parameters)


def _custom_tool(tool: dict[str, Any], field: str) -> dict[str, Any]:
    """A tool that takes a free text: for the engines, a function with one text."""
    if not isinstance(tool.get("name"), str) or not tool["name"]:
        raise refuse(f"{field}.name", "a tool must have a name.")
    lines = [str(tool.get("description") or "")]
    wanted = tool.get("format") if isinstance(tool.get("format"), dict) else {}
    if wanted.get("type") == "grammar":
        # Explained to the model, not imposed: no engine reads it.
        warn_ignored("tools.format.grammar")
        lines.append(f"The input must follow this {wanted.get('syntax')} grammar:\n{wanted.get('definition')}")
    text = {"type": "string", "description": "The whole input of the tool, as plain text."}
    parameters = {"type": "object", "properties": {"input": text}, "required": ["input"]}
    return _described(tool["name"], "\n".join(filter(None, lines)), parameters)


def _described(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


def read_tool_choice(choice: Any, tools: list[dict[str, Any]]) -> tuple[Any, list[dict[str, Any]]]:
    """The choice for the engine, and the tools that it leaves."""
    if isinstance(choice, str):
        return choice, tools
    kind = choice.get("type") if isinstance(choice, dict) else None
    if kind in ("function", "custom"):
        nested = choice.get("function")
        name = nested.get("name") if isinstance(nested, dict) else choice.get("name")
        return {"type": "function", "function": {"name": name}}, tools
    if kind == "allowed_tools":
        allowed = {tool.get("name") for tool in choice.get("tools") or [] if isinstance(tool, dict)}
        return choice.get("mode") or "auto", [tool for tool in tools if tool["function"]["name"] in allowed]
    raise refuse("tool_choice", "must be auto, none, required, one of the tools of the request, or allowed_tools.")
