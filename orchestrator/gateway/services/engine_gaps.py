"""What the engines leave out of a chat request without a word (MLX-190)."""

from __future__ import annotations

from typing import Any

from orchestrator.gateway.protocol.request_checks import refuse, warn_ignored
from orchestrator.gateway.router import GatewayTarget

_MUST_CALL = (
    "You must call one or more of the available functions to answer the user's request. "
    "Do not answer directly without calling a function."
)
# No engine reads them. The value that asks for nothing is not worth a line in the log.
_WITHOUT_EFFECT: dict[str, object] = {
    "parallel_tool_calls": True, "prediction": None, "service_tier": "auto", "store": False,
    "verbosity": None, "web_search_options": None,
}


def check_chat_options(body: dict[str, Any]) -> None:
    """Refuse the options that change the answer and that no engine reads. Write the others in the log."""
    check_one_answer(body)
    for old in ("functions", "function_call"):
        if body.get(old):
            raise refuse(old, "this old option is not read. Use tools and tool_choice.")
    if "audio" in (body.get("modalities") or ()):
        raise refuse("modalities", "a chat model answers with text only. Use /v1/audio/speech for a voice.")
    for option, usual in _WITHOUT_EFFECT.items():
        if body.get(option) not in (None, usual):
            warn_ignored(option)


def check_one_answer(body: dict[str, Any]) -> None:
    if body.get("n") not in (None, 1):
        raise refuse("n", "a model of Nadir gives one answer by request. Send the request several times.")


def apply_tool_choice(target: GatewayTarget, body: dict[str, Any]) -> dict[str, Any]:
    """mlx-lm does not read ``tool_choice``: the gateway does what mlx-vlm does itself.

    ``none`` takes the tools away, a named tool stays alone, and the model is told that it must call.
    """
    if target.launch_mode != "TEXT" or body.get("tool_choice") in (None, "auto"):
        return body
    sent = {key: value for key, value in body.items() if key != "tool_choice"}
    choice, tools = body["tool_choice"], body.get("tools") or []
    if choice == "none":
        sent.pop("tools", None)
        return sent
    if choice == "required":
        if not tools:
            raise refuse("tool_choice", "required needs at least one tool.")
        return sent | {"messages": _told(body.get("messages"), _MUST_CALL)}
    name = _function_name(choice)
    if not name:
        raise refuse("tool_choice", "must be auto, none, required, or one function of the request.")
    chosen = [tool for tool in tools if _function_name(tool) == name]
    if not chosen:
        raise refuse("tool_choice", f"there is no tool named {name[:80]!r} in the request.")
    order = f"You must call the {name!r} function to answer the user's request. Do not answer directly."
    return sent | {"tools": chosen, "messages": _told(body.get("messages"), order)}


def _function_name(tool: Any) -> str | None:
    function = tool.get("function") if isinstance(tool, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    return name if isinstance(name, str) and name else None


def _told(messages: Any, order: str) -> Any:
    """The order at the end of the last question: the start of the conversation stays in the memory of the engine."""
    if not isinstance(messages, list):
        return messages
    told = list(messages)
    for index in range(len(told) - 1, -1, -1):
        message = told[index]
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, list):
                content = [*content, {"type": "text", "text": f"\n\n{order}"}]
            else:
                content = f"{content or ''}\n\n{order}"
            told[index] = {**message, "content": content}
            return told
    return [*told, {"role": "user", "content": order}]
