"""Small tools that Nadir has itself: the date, a calculator, a text counter (MLX-273), the cost (MLX-274).

They are chosen as an MCP server is, under the name ``basic-tools``. They run in Nadir, without the
network, and only read. A model reads their descriptions with each message: keep them few and short.
"""

from __future__ import annotations

import json
import re
import unicodedata
from calendar import monthrange
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

from django.utils import timezone
from mcp.types import Tool, ToolAnnotations
from pydantic import ValidationError, validate_call

from orchestrator.exact_math import calculate as exact_result
from orchestrator.mcp_servers import BASIC_TOOLS, Server
from orchestrator.own_usage import Asker, usage_since

_WORKING_DAYS = "Working days are Monday to Friday. Public holidays are not removed."
_LARGEST_AMOUNT = 1_000_000
_WORD = re.compile(r"\w+(?:['’-]\w+)*")
_BLANK_LINES = re.compile(r"\n\s*\n")
_NOT_A_DATE = "Write a date as 2026-12-31, or today."
_NOT_A_MOMENT = "Write the moment as 2026-12-31T14:30, as 14:30 for today, or today."
_OUT_OF_CALENDAR = "This date is out of the calendar: years go from 1 to 9999."


class _CannotDo(ValueError):
    """What the model asked has no answer, with what it can change."""


# --- Dates ---


def _now(time_zone: str | None = None) -> dict[str, Any]:
    try:
        now = timezone.localtime(timezone=ZoneInfo(time_zone) if time_zone else None)
    except (KeyError, OSError, ValueError):
        raise _CannotDo("This time zone is not known. Write it as Europe/Paris or America/New_York.") from None
    return {
        "date": now.date().isoformat(), "day": f"{now:%A}", "time": f"{now:%H:%M:%S}",
        "time_zone": time_zone or timezone.get_default_timezone_name(), "utc_offset": f"{now:%:z}", "week": now.isocalendar().week,
    }


def _date_add(
    date: str, amount: int, unit: Literal["days", "weeks", "months", "years", "working_days"]
) -> dict[str, Any]:
    start = _day(date)
    if abs(amount) > _LARGEST_AMOUNT:
        raise _CannotDo(_OUT_OF_CALENDAR)
    try:
        if unit == "working_days":
            end = _add_working_days(start, amount)
        elif unit in ("months", "years"):
            end = _add_months(start, amount * (12 if unit == "years" else 1))
        else:
            end = start + timedelta(days=amount * (7 if unit == "weeks" else 1))
    except (OverflowError, ValueError):
        raise _CannotDo(_OUT_OF_CALENDAR) from None
    return {"date": end.isoformat(), "day": f"{end:%A}"} | ({"note": _WORKING_DAYS} if unit == "working_days" else {})


def _date_between(start: str, end: str) -> dict[str, Any]:
    first, last = sorted((_day(start), _day(end)))
    days = (last - first).days
    months = (last.year - first.year) * 12 + last.month - first.month
    if _add_months(first, months) > last:
        months -= 1
    rest = (last - _add_months(first, months)).days
    return {
        "days": days, "weeks_and_days": [days // 7, days % 7], "years_months_days": [months // 12, months % 12, rest],
        "working_days": _working_days(first, last),
        **({"order": "The end is before the start."} if _day(end) < _day(start) else {}),
        "note": f"The first day is not counted, the last one is. {_WORKING_DAYS}",
    }


def _day(text: str) -> date:
    text = text.strip()
    if text.lower() == "today":
        return timezone.localdate()
    try:
        # A model often gives the hour too.
        return datetime.fromisoformat(text).date()
    except ValueError:
        raise _CannotDo(_NOT_A_DATE) from None


def _add_months(day: date, months: int) -> date:
    """31 January and one month: the last day of February."""
    year, month = divmod(day.year * 12 + day.month - 1 + months, 12)
    return day.replace(year=year, month=month + 1, day=min(day.day, monthrange(year, month + 1)[1]))


def _add_working_days(day: date, amount: int) -> date:
    if not amount:
        return day
    step = 1 if amount > 0 else -1
    # From a week-end, the count starts at the working day before it, or after it when going back.
    while day.weekday() > 4:
        day -= timedelta(days=step)
    weeks, rest = divmod(abs(amount), 5)
    day += timedelta(weeks=weeks * step)
    while rest:
        day += timedelta(days=step)
        rest -= day.weekday() < 5
    return day


def _working_days(first: date, last: date) -> int:
    weeks, rest = divmod((last - first).days, 7)
    return weeks * 5 + sum((last - timedelta(days=back)).weekday() < 5 for back in range(rest))


# --- Numbers and texts ---


def _calculate(expression: str) -> dict[str, Any]:
    result, is_exact = exact_result(expression)
    return {"result": result} | ({} if is_exact else {"rounded": True})


def _count_text(text: str, find: str | None = None) -> dict[str, Any]:
    # An accent can be a character of its own.
    text = unicodedata.normalize("NFC", text)
    counted = {
        "words": len(_WORD.findall(text)), "characters": len(text),
        "characters_without_spaces": sum(not character.isspace() for character in text),
        "lines": len(text.splitlines()), "paragraphs": sum(bool(part.strip()) for part in _BLANK_LINES.split(text)),
    }
    if find:
        wanted = re.escape(unicodedata.normalize("NFC", find))
        counted["found"] = len(re.findall(wanted, text, re.IGNORECASE))
        counted["found_as_a_whole_word"] = len(re.findall(rf"(?<!\w){wanted}(?!\w)", text, re.IGNORECASE))
    return counted


# --- What the asker used ---


def _usage(asker: Asker, /, since: str = "today") -> dict[str, Any]:
    start = _moment(since)
    if start > timezone.now():
        raise _CannotDo("This moment is in the future. Give the time when the work started.")
    told = usage_since(asker, start)
    notes = ["These numbers are complete: answer with them. Nadir has no separate cost for each answer, do not look for it."]
    if "since_this_question" in told:
        notes.append("since_this_question is not in the totals, and grows until the end of your answer.")
    if "without_a_price" in told:
        notes.append("Some models have no price in Nadir: their cost is not known, it is not zero.")
    return {"note": " ".join(notes), "since": timezone.localtime(start).isoformat(timespec="minutes"), **told}


def _moment(text: str) -> datetime:
    """In the time zone of the Mac, unless the text has its own."""
    text = text.strip()
    today = timezone.localdate()
    try:
        if text.lower() == "today":
            moment = datetime.combine(today, time())
        elif len(text) <= len("23:59:59") and ":" in text:
            moment = datetime.combine(today, time.fromisoformat(text))
        else:
            moment = datetime.fromisoformat(text)
        # The register is in UTC: near the year 1, a moment can have none.
        return (moment if moment.tzinfo else timezone.make_aware(moment)).astimezone(UTC)
    except (ValueError, OverflowError):
        raise _CannotDo(_NOT_A_MOMENT) from None


# --- What a model sees ---


def _tool(name: str, description: str, properties: dict[str, Any], *, optional: tuple[str, ...] = ()) -> Tool:
    return Tool(
        name=name, description=description, annotations=ToolAnnotations(readOnlyHint=True),
        inputSchema={
            "type": "object", "properties": properties, "required": [key for key in properties if key not in optional],
        },
    )


_TEXT = {"type": "string"}
_DATE = {"type": "string", "description": "YYYY-MM-DD, or today"}
_RUN: dict[str, Callable[..., dict[str, Any]]] = {
    "now": _now, "date_add": _date_add, "date_between": _date_between, "calculate": _calculate, "count_text": _count_text,
    "usage": _usage,
}
# Asked more often without another action, a model goes round in circles: it looks for a detail that is not there.
MOST_USAGE_IN_A_ROW = 3
ENOUGH_USAGE = "You already have the numbers of usage, and they are right. Answer the user now, with the first ones you received."
# They receive the asker from Nadir, never from the model.
_ABOUT_THE_ASKER = frozenset({"usage"})
BASIC = Server(
    BASIC_TOOLS,
    trusts_reads=True,
    allowed=tuple(_RUN),
    tools=(
        _tool("now", "The current date, day, time and week number.", {
            "time_zone": {"type": "string", "description": "Such as Asia/Tokyo. Default: the zone of the user"},
        }, optional=("time_zone",)),
        _tool("date_add", "The date, and its day of the week, some time after or before a date. An amount of 0 gives the day of a date.", {
            "date": _DATE,
            "amount": {"type": "integer", "description": "Negative to go back"},
            "unit": {"type": "string", "enum": ["days", "weeks", "months", "years", "working_days"]},
        }),
        _tool("date_between", "The time between two dates: days, weeks, months, years and working days.", {"start": _DATE, "end": _DATE}),
        _tool("calculate", "Exact calculator. Use it for any calculation that is not trivial.", {
            "expression": {
                "type": "string",
                "description": "Such as round(1250 * 1.2 ** 3, 2). It knows + - * / ** ( ) pi, and "
                "sqrt round floor ceil abs mod min max sum avg ln log10 exp",
            },
        }),
        _tool("count_text", "Counts the words, characters, lines and paragraphs of a text, and how many times it holds a word or a letter.", {
            "text": _TEXT, "find": {"type": "string", "description": "What to count in the text"},
        }, optional=("find",)),
        _tool("usage", "What you really used and cost since a moment: requests, tokens, money. Never guess them.", {
            "since": {
                "type": "string",
                "description": "YYYY-MM-DDTHH:MM, HH:MM or today (default). For a conversation: the time of its first message",
            },
        }, optional=("since",)),
    ),
)
_CHECKED = {name: validate_call(function) for name, function in _RUN.items()}


def run_basic_tool(name: str, values: dict[str, Any], asker: Asker) -> tuple[str, bool]:
    """What a tool gave, and whether it failed. The reason is for the model, that can try again."""
    # Many models write null for what they leave out.
    values = {key: value for key, value in values.items() if value is not None}
    try:
        result = _CHECKED[name](*([asker] if name in _ABOUT_THE_ASKER else []), **values)
    except ValidationError as error:
        # Without the values: a text can be long.
        reasons = [f"{'.'.join(map(str, problem['loc']))}: {problem['msg']}" for problem in error.errors(include_url=False)]
        return "; ".join(reasons)[:500], True
    except ValueError as error:
        return str(error), True
    return json.dumps(result, ensure_ascii=False), False
