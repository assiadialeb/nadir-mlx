"""An OCR model reads one page: with several, it skips some and mixes others (MLX-262)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from orchestrator.model_utils import is_ocr_model
from orchestrator.models import InferenceInstance
from orchestrator.playground import UNREACHABLE, chat_request, stream_answer

# Without an instruction, DeepSeek-OCR describes pictures that do not exist. GLM-OCR also understands this one.
_READ = "Free OCR."
_CUT = "This page is not complete: it reached the maximum length, or the model repeated itself."


def page_requests(data: dict[str, Any], instance: InferenceInstance) -> list[dict[str, Any]]:
    """A request for each picture of the last message, without the rest of the conversation. Empty: ask as usual.

    Raises:
        ValueError: with a message for the user.
    """
    items = data.get("messages")
    last = items[-1] if isinstance(items, list) and items else None
    if not isinstance(last, dict) or not isinstance(last.get("images"), list) or not is_ocr_model(instance):
        return []
    # Without its date: the model would take it for a text to read.
    question = {**last, "at": None, "text": str(last.get("text") or "").strip() or _READ}
    return [
        chat_request({**data, "servers": [], "messages": [{**question, "images": [image]}]}, instance)
        for image in last["images"]
    ]


def read_pages(requests: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """The answers one after the other, as one. A page that fails does not stop the next ones."""
    if len(requests) == 1:
        yield from stream_answer(requests[0])
        return
    ends: list[dict[str, Any]] = []
    space = ""
    for number, request in enumerate(requests, 1):
        yield {"text": f"{space}## Page {number}\n\n"}
        space = "\n\n"
        for event in stream_answer(request):
            is_end = "done" in event or "error" in event
            if is_end:
                ends.append(event)
            yield {"text": _problem(event)} if is_end else event
        if _stops_all(ends[-1]):
            yield ends[-1]
            return
    read = [end["done"] for end in ends if "done" in end]
    # The text says which pages failed.
    yield {"done": _total(read)} if read else ends[-1]


def _stops_all(end: dict[str, Any]) -> bool:
    return bool(end.get("is_blocked")) or end.get("error") == UNREACHABLE


def _problem(end: dict[str, Any]) -> str:
    """What the text says at the end of a page; empty when it is complete."""
    problem = end.get("error") or (_CUT if end["done"]["is_cut"] else "")
    return f"\n\n*{problem}*" if problem else ""


def _total(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """The first word is the one of the first page. No speed: each page has its own."""
    total = {
        name: sum(summary.get(name, 0) for summary in summaries)
        for name in ("tokens", "prompt_tokens", "reused_tokens") if any(name in summary for summary in summaries)
    }
    if "first_token_ms" in summaries[0]:
        total["first_token_ms"] = summaries[0]["first_token_ms"]
    # Each page says it: a model that reads a page cannot go on with "Continue".
    return {**total, "is_cut": False}
