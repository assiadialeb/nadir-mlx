"""The texts and images that the Playground gives to a model made to translate (MLX-319)."""

from __future__ import annotations

from typing import Any

from orchestrator.models import InferenceInstance
from orchestrator.playground import api_messages, chosen_special, model_alias
from orchestrator.translation import SOURCE, SOURCE_OPTION, TARGET, TARGET_OPTION, Translation, known_code


def translation_requests(
    data: dict[str, Any], instance: InferenceInstance, translation: Translation
) -> list[dict[str, Any]]:
    """One request for the text, or one for each image: the model reads a single one at a time.

    Raises:
        ValueError: with a message for the user.
    """
    text, images = str(data.get("text") or "").strip(), data.get("images")
    if text and images:
        raise ValueError("This model translates a text, or images, not both. Send one, then the other.")
    if not text and not images:
        raise ValueError("Write a text first.")
    [message] = api_messages([{"role": "user", "text": text, "images": images}], sees_images=True, knows_tools=False)
    contents = [message["content"]] if text else [[part] for part in message["content"]]
    special = chosen_special(data, instance)
    codes = {
        field: data.get(asked) or getattr(special, option, "") or getattr(translation, option)
        for field, asked, option in ((SOURCE, "source", SOURCE_OPTION), (TARGET, "target", TARGET_OPTION))
    }
    if not all(known_code(code, translation.languages) for code in codes.values()):
        raise ValueError("Choose the language of the text, and the one to translate into.")
    return [
        {
            "model": special.name if special else model_alias(instance), **codes, "stream": True,
            "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": content}],
        }
        for content in contents
    ]
