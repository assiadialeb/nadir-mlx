"""The Playground page, and the answers it shows."""

from __future__ import annotations

import json
from collections.abc import Iterator

from django.contrib.auth.decorators import login_required
from django.http import HttpRequest, HttpResponse, JsonResponse, StreamingHttpResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

from .playground import MAX_TOKENS_LIMIT, MOST_IMAGES, chat_models, chat_request, stream_answer

# Eight pictures, already made smaller by the page, and a long conversation.
_MOST_BYTES = 40 * 1024 * 1024


@login_required
@require_GET
def playground_view(request: HttpRequest) -> HttpResponse:
    return render(request, "orchestrator/playground.html", {
        "models": chat_models(),
        "chosen": request.GET.get("model", ""),
        "max_tokens_limit": MAX_TOKENS_LIMIT,
        "most_images": MOST_IMAGES,
    })


@login_required
@require_POST
def chat_view(request: HttpRequest) -> HttpResponse:
    """Answer with one JSON event per line, as the model writes."""
    # Read here: request.body has a lower limit, made for forms.
    body = request.read(_MOST_BYTES + 1)
    if len(body) > _MOST_BYTES:
        return JsonResponse({"error": "This conversation is too large. Start a new one."}, status=413)
    try:
        chat = chat_request(json.loads(body))
    except ValueError as error:
        reason = "The page sent an unexpected message. Reload it."
        return JsonResponse(
            {"error": reason if isinstance(error, json.JSONDecodeError) else str(error)}, status=400
        )

    def lines() -> Iterator[str]:
        for event in stream_answer(chat):
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingHttpResponse(
        lines(), content_type="application/x-ndjson", headers={"Cache-Control": "no-store"}
    )
