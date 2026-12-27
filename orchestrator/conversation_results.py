"""The results of a long conversation, in plain words (MLX-192)."""

from __future__ import annotations

from typing import Any

from orchestrator.benchmark_results import duration, rate, with_widths
from orchestrator.conversation_benchmark import GROWING, TOOLS, TURNS, part_verdicts

_ANSWERS = {
    "reused": (
        "This model reuses the conversation",
        "It reads only what is new. A long conversation stays quick to answer.",
    ),
    "again": (
        "This model reads everything again",
        "At each message, it reads the whole conversation. The longer it is, the longer the wait.",
    ),
    "partly": (
        "This model reuses a part of the conversation",
        "Some messages made it read again what it had already read: the table shows which ones.",
    ),
}
_NO_ANSWER = (
    "This test cannot tell",
    "Too few messages were answered, or this model reads too fast to see a difference. Try the full test.",
)
_PARTS = ((GROWING, "Growing conversation"), (TURNS, "Two conversations in turn"), (TOOLS, "Conversation with tools"))
_STATES = {
    "reused": ("Reused", "dot--ready"),
    "partly": ("Partly reused", "dot--busy"),
    "again": ("Read again", "dot--failed"),
}


def _measured(results: dict[str, Any] | None) -> dict[str, Any]:
    return (results or {}).get("conversation") or {}


def message_rows(results: dict[str, Any] | None) -> list[dict[str, Any]]:
    """One line for each message, in the order they were sent."""
    names = dict(_PARTS)
    return [
        {
            "part": names[row["part"]],
            "label": row["label"],
            "tokens": f"{row['prompt_tokens']:,}",
            "already_read": _already_read(row),
            "starts": duration(row["starts_ms"]),
            "starts_value": row["starts_ms"],
            "speed": rate(row["speed"]),
        }
        for row in _measured(results).get("messages") or []
    ]


def _already_read(row: dict[str, Any]) -> str:
    cached = row["cached_tokens"]
    return "—" if cached is None else f"{cached:,} ({100 * cached / row['prompt_tokens']:.0f}%)"


def conversation_page(results: dict[str, Any] | None) -> dict[str, Any] | None:
    """What the page of a result shows; None when the test was another one."""
    measured = _measured(results)
    if not measured:
        return None
    verdicts = part_verdicts(measured)
    rows = message_rows(results)
    with_widths(rows, "starts_value", "starts_width")
    title, text = _ANSWERS.get(verdicts.get(GROWING, ""), _NO_ANSWER)
    parts = []
    for part, name in _PARTS:
        label, dot = _STATES.get(verdicts.get(part, ""), ("Not measured", "dot--stopped"))
        parts.append({"name": name, "label": label, "dot": dot})
    return {"title": title, "text": text, "parts": parts, "rows": rows}


def compared_messages(*sides: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The messages that two results share, one next to the other."""
    left, right = (messages_by_name(results) for results in sides)
    shared = [name for name in left if name in right]
    with_widths([side[name] for side in (left, right) for name in shared], "starts_value", "starts_width")
    return [{"label": name, "a": left[name], "b": right[name]} for name in shared]


def messages_by_name(results: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    return {f"{row['part']}: {row['label'].lower()}": row for row in message_rows(results)}
