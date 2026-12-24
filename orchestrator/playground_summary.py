"""The summary of a long conversation of the Playground (MLX-200)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from orchestrator.conversation_summary import (
    Count,
    Plan,
    SummaryError,
    checked_summary,
    is_nearly_full,
    is_worth_it,
    prepare,
    tokens_of,
)
from orchestrator.models import InferenceInstance
from orchestrator.playground import NOW, api_messages, chosen_special, model_alias, stream_answer
from orchestrator.skills import context_tokens, token_counter


def _plan(data: dict[str, Any], instance: InferenceInstance, count: Count) -> Plan:
    items = data.get("messages")
    if not isinstance(items, list):
        raise ValueError("The page sent an unexpected message. Reload it.")
    return prepare(_messages(items), count, context_tokens(instance), reserved=count(_special_prompt(data, instance)))


def _messages(items: list[Any]) -> list[dict[str, Any]]:
    """One message for each of the page: it must know how many are replaced."""
    messages = []
    last_day = ""
    for item in items:
        day = str(item.get("at") or "")[:10] if isinstance(item, dict) else ""
        # The date once for each day: small models copy it again and again.
        shown = {**item, "at": ""} if day and day == last_day else item
        last_day = day or last_day
        message = api_messages([shown], sees_images=True, knows_tools=True)[0]
        messages.append({**message, "content": _with_past_dates(message["content"])})
    return messages


def _with_past_dates(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    """The date of a former message is not the one of now."""
    if isinstance(content, str):
        return f"[Written on {content.removeprefix(NOW)}" if content.startswith(NOW) else content
    return [{**part, "text": _with_past_dates(part["text"])} if part["type"] == "text" else part for part in content]


def _special_prompt(data: dict[str, Any], instance: InferenceInstance) -> str:
    """The gateway adds it to each request."""
    special = chosen_special(data, instance)
    return special.system_prompt if special else ""


def needs_summary(data: dict[str, Any], instance: InferenceInstance, request: dict[str, Any]) -> bool:
    """Whether the conversation comes close to the limit of the model, and a summary would help."""
    limit = context_tokens(instance)
    if limit is None:
        return False
    count = token_counter(instance)[0]
    besides = json.dumps(request.get("tools") or "", ensure_ascii=False) + _special_prompt(data, instance)
    if not is_nearly_full(tokens_of(request["messages"], count) + count(besides), limit):
        return False
    try:
        return is_worth_it(_plan(data, instance, count), limit)
    except SummaryError:
        return False


def summarize(data: dict[str, Any], instance: InferenceInstance) -> Iterator[dict[str, Any]]:
    """The events of a summary: ``text`` as the model writes, then ``summary`` or ``error``.

    Raises:
        ValueError: with a message for the user.
    """
    count = token_counter(instance)[0]
    plan = _plan(data, instance, count)
    special = chosen_special(data, instance)
    request = {
        # The same name as the conversation: the same protection rules read the request.
        "model": special.name if special else model_alias(instance),
        "messages": [{"role": "user", "content": plan.question}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": plan.max_tokens,
        # Steady, but a second try can give another text.
        "temperature": 0.3,
        # The reasoning would take the room of the summary.
        "reasoning_effort": "none",
    }
    return _summary_events(request, plan, count)


def _summary_events(request: dict[str, Any], plan: Plan, count: Count) -> Iterator[dict[str, Any]]:
    text = ""
    for event in stream_answer(request):
        text += event.get("text", "")
        if "done" not in event:
            yield event
            continue
        try:
            summary = checked_summary(text, plan, count, is_cut=event["done"]["is_cut"])
        except SummaryError as error:
            yield {"error": str(error)}
            return
        yield {"summary": {"text": summary, "count": plan.end, "is_shortened": plan.is_shortened}}
