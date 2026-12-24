"""A guess of the tokens of a chat request, when the model does not count them."""

from __future__ import annotations

from typing import Any

from orchestrator.gateway.protocol.stable_json import stable_json_dumps

_CHARACTERS_PER_TOKEN = 4
# The engines cut an image in 256 to 1500 tokens, by its size and by the model.
_TOKENS_PER_IMAGE = 1000


def estimate_text_tokens(characters: int) -> int:
    return -(-characters // _CHARACTERS_PER_TOKEN)


def estimate_chat_tokens(chat: dict[str, Any]) -> int:
    """The text of the messages, the calls and the descriptions of the tools, and the images."""
    texts: list[str] = []
    images = 0
    for message in chat.get("messages") or []:
        content = message.get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        for part in parts:
            if part.get("type") == "image_url":
                images += 1
            else:
                texts.append(str(part.get("text") or ""))
        texts.extend(stable_json_dumps(call.get("function")) for call in message.get("tool_calls") or [])
    texts.extend(stable_json_dumps(tool) for tool in chat.get("tools") or [])
    characters = len("\n".join(filter(None, texts)))
    return estimate_text_tokens(characters) + images * _TOKENS_PER_IMAGE
