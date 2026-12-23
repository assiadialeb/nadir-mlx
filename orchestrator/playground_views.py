"""The Playground page, and the answers it shows."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from django.contrib.auth.decorators import login_required
from django.http import HttpRequest, HttpResponse, JsonResponse, StreamingHttpResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

from .model_rows import model_kind
from .playground import MAX_TOKENS_LIMIT, MOST_IMAGES, chat_request, chosen_model, playground_models, stream_answer
from .playground_images import QUALITIES, SIZES, image_request, make_image
from .playground_voice import LANGUAGES, MOST_SOUND_BYTES, VOICES, sound_request, speak, speech_request, transcribe
from .skills import all_skills

# Eight pictures, already made smaller by the page, and a long conversation. Or a sound file.
_MOST_BYTES = 40 * 1024 * 1024


@login_required
@require_GET
def playground_view(request: HttpRequest) -> HttpResponse:
    return render(request, "orchestrator/playground.html", {
        "models": [{**model, "kind": model_kind(model["mode"])["kind"]} for model in playground_models()],
        "chosen": request.GET.get("model", ""),
        "max_tokens_limit": MAX_TOKENS_LIMIT,
        "most_images": MOST_IMAGES,
        "sizes": SIZES,
        "qualities": QUALITIES,
        "voices": VOICES,
        "languages": LANGUAGES,
        "most_sound_bytes": MOST_SOUND_BYTES,
        "skills": [skill for skill in all_skills() if skill.is_on],
    })


def _answer(data: Any) -> Iterator[dict[str, Any]]:
    """What the chosen model does with the message."""
    instance = chosen_model(data)
    if instance.launch_mode == "IMAGE":
        return make_image(image_request(data, instance))
    if instance.launch_mode == "TTS":
        return speak(speech_request(data, instance))
    if instance.launch_mode == "STT":
        return transcribe(sound_request(data, instance))
    return stream_answer(chat_request(data, instance))


@login_required
@require_POST
def chat_view(request: HttpRequest) -> HttpResponse:
    """Answer with one JSON event per line, as the model writes."""
    # Read here: request.body has a lower limit, made for forms.
    body = request.read(_MOST_BYTES + 1)
    if len(body) > _MOST_BYTES:
        return JsonResponse({"error": "This is too large. Start a new conversation, or choose a smaller file."}, status=413)
    try:
        events = _answer(json.loads(body))
    except ValueError as error:
        reason = "The page sent an unexpected message. Reload it."
        return JsonResponse(
            {"error": reason if isinstance(error, json.JSONDecodeError) else str(error)}, status=400
        )

    def lines() -> Iterator[str]:
        for event in events:
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingHttpResponse(
        lines(), content_type="application/x-ndjson", headers={"Cache-Control": "no-store"}
    )
