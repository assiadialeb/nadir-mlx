"""The Playground page, and the answers it shows."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from django.contrib.auth.decorators import login_required
from django.http import HttpRequest, HttpResponse, JsonResponse, StreamingHttpResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

from .audio_models import LONGEST_DESCRIPTION
from .model_rows import model_kind
from .pdf_pages import pages_of
from .playground import MAX_TOKENS_LIMIT, MOST_IMAGES, chat_request, chosen_model, playground_models, stream_answer
from .playground_images import QUALITIES, SIZES, image_request, make_image
from .playground_pages import page_requests, read_pages
from .playground_summary import needs_summary, summarize
from .playground_tools import MOST_CALLS, ready_servers, run_call
from .playground_translation import translation_requests
from .playground_voice import DESCRIPTIONS, LANGUAGES, MOST_SOUND_BYTES, VOICES, sound_request, speak, speech_request, transcribe
from .skills import all_skills
from .translation import translation_of

# Thirty scanned pages (33 MB) and a long conversation. Or a sound file.
_MOST_BYTES = 40 * 1024 * 1024

_TOOLS_REFUSED = "Only an administrator can let a model use tools."


@login_required
@require_GET
def playground_view(request: HttpRequest) -> HttpResponse:
    models = [
        {**model, "kind": model_kind(model["mode"])["kind"]} for model in playground_models()
    ]
    chosen = request.GET.get("model", "")
    return render(request, "orchestrator/playground.html", {
        "models": models,
        "most_calls": MOST_CALLS,
        "chosen": chosen,
        # Without this, the browser would choose the first model of the menu.
        "is_chosen_gone": bool(chosen and models) and all(model["key"] != chosen for model in models),
        "max_tokens_limit": MAX_TOKENS_LIMIT,
        "most_images": MOST_IMAGES,
        "sizes": SIZES,
        "qualities": QUALITIES,
        "voices": VOICES,
        "own_voices": {model["folder"]: model["voices"] for model in models if model["voices"] is not None},
        "added_voices": {model["folder"]: model["added_voices"] for model in models if model["added_voices"]},
        "described": [model["folder"] for model in models if model["is_described"]],
        "descriptions": DESCRIPTIONS,
        "longest_description": LONGEST_DESCRIPTION,
        "languages": LANGUAGES,
        # One menu for all the models made to translate: a wrong choice is refused.
        "translations": {code: name for model in models for code, name in model["languages"].items()},
        "most_sound_bytes": MOST_SOUND_BYTES,
        "servers": ready_servers(),
        "skills": [skill for skill in all_skills() if skill.is_on],
    })


def _answer(data: Any, *, is_staff: bool) -> Iterator[dict[str, Any]]:
    """What the chosen model does with the message."""
    instance = chosen_model(data)
    if instance.launch_mode == "IMAGE":
        return make_image(image_request(data, instance))
    if instance.launch_mode == "TTS":
        return speak(speech_request(data, instance))
    if instance.launch_mode == "STT":
        return transcribe(sound_request(data, instance))
    if translation := translation_of(instance):
        return read_pages(translation_requests(data, instance, translation))
    if data.get("servers") and not is_staff:
        raise ValueError(_TOOLS_REFUSED)
    if data.get("summarize") is True:
        return summarize(data, instance)
    if pages := page_requests(data, instance):
        return read_pages(pages)
    question = chat_request(data, instance)
    if data.get("can_summarize") is True and needs_summary(data, instance, question):
        # The page makes the summary, then asks again.
        return iter([{"is_full": True}])
    return stream_answer(question, data.get("servers") or ())


@login_required
@require_POST
def chat_view(request: HttpRequest) -> HttpResponse:
    """Answer with one JSON event per line, as the model writes."""
    # Read here: request.body has a lower limit, made for forms.
    body = request.read(_MOST_BYTES + 1)
    if len(body) > _MOST_BYTES:
        return JsonResponse({"error": "This is too large. Start a new conversation, or choose a smaller file."}, status=413)
    try:
        events = _answer(json.loads(body), is_staff=request.user.is_staff)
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


@login_required
@require_POST
def pages_view(request: HttpRequest) -> JsonResponse:
    """The pages of a PDF as pictures: the page shows them, then sends them like the others."""
    pdf = request.read(_MOST_BYTES + 1)
    if len(pdf) > _MOST_BYTES:
        return JsonResponse({"error": f"This PDF is too large: {_MOST_BYTES // 1024**2} MB at most."}, status=413)
    try:
        return JsonResponse(pages_of(pdf, MOST_IMAGES))
    except ValueError as error:
        return JsonResponse({"error": str(error)}, status=400)


@login_required
@require_POST
def run_tool_view(request: HttpRequest) -> JsonResponse:
    """Run a tool that the model asked for, once the page has the agreement of the user."""
    if not request.user.is_staff:
        return JsonResponse({"error": _TOOLS_REFUSED}, status=403)
    try:
        data = json.loads(request.body)
        return JsonResponse(run_call(data, chosen_model(data)))
    except json.JSONDecodeError:
        return JsonResponse({"error": "The page sent an unexpected message. Reload it."}, status=400)
    except ValueError as error:
        return JsonResponse({"error": str(error)}, status=400)
