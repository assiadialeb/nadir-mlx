"""Give their two languages to the models made to translate, in the server of mlx-vlm (MLX-319).

The server only keeps the text of a message. Here the languages stay with it, and the model receives the one form that
its own template accepts.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from orchestrator.model_utils import chat_template
from orchestrator.translation import SAMPLE, SOURCE, TARGET, languages_in

_IMAGE = "<start_of_image>"


def install_in_mlx_vlm(model_path: Path) -> None:
    if not languages_in(chat_template(str(model_path))):
        return
    server = importlib.import_module("mlx_vlm.server.openai")
    write = importlib.import_module("mlx_vlm.prompt_utils").get_chat_template
    usual = server._chat_message_to_prompt

    def _chat_message_to_prompt(message: dict[str, Any]) -> dict[str, Any]:
        return {**usual(message), **{key: message[key] for key in (SOURCE, TARGET) if message.get(key)}}

    def apply_chat_template(processor: Any, _config: Any, messages: list[dict[str, Any]], **options: Any) -> Any:
        return write(processor, [_for_the_template(messages[-1], options.get("num_images", 0))], True)

    server._chat_message_to_prompt, server.apply_chat_template = _chat_message_to_prompt, apply_chat_template


def _for_the_template(message: dict[str, Any], images: int) -> dict[str, Any]:
    """Nadir sends one message: a text, or an image."""
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(str(part.get("text") or "") for part in content if part.get("type") == "text")
    part = {"type": "image"} if images else {"type": "text", "text": str(content or "").replace(_IMAGE, "")}
    return {"role": "user", "content": [{**SAMPLE, **{key: message[key] for key in (SOURCE, TARGET) if key in message}, **part}]}
