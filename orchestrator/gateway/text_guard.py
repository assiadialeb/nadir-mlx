"""Apply the protection rules to the texts of one request, whole or in pieces (MLX-186)."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from orchestrator.protection import BLOCK, MASK, OFF, OwnRule, ProtectionError, Rules, SizeRule, WordsRule
from orchestrator.protection_finders import Found, held_from, with_what_comes_before
from orchestrator.protection_lines import Lines, lines_of

QUESTION, ANSWER = "question", "answer"
# Hidden by Nadir in the question: only this one is put back in the answer.
HIDDEN = re.compile(r"\[[A-Z0-9_]{1,40}_[0-9]{1,6}\]")
_START_OF_HIDDEN = re.compile(r"\[[A-Z0-9_]{0,47}\Z")
# What a pattern reads before a value.
_CONTEXT = 3
_LABELS = {
    "EMAIL": "an email address", "PHONE": "a phone number", "IBAN": "an IBAN", "CARD": "a bank card number",
    "SOCIAL_SECURITY": "a social security number", "SECRET": "a secret", "WORD": "a forbidden word",
}


_REFUSAL = "Blocked by a protection rule of Nadir: "
# Where a value of the question can be.
_ASKED, _TOOL = "the question holds", "the result of a tool holds"
_EARLIER, _INSTRUCTIONS = "an earlier message holds", "the instructions hold"


class Blocked(Exception):
    """A rule refuses this text. The message says why, never the value."""


@dataclass
class Values:
    """The values hidden in one request. They are never written anywhere, and go with it."""

    by_mark: dict[str, str] = field(default_factory=dict)
    marks: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def hide(self, value: str, label: str) -> str:
        if value not in self.marks:
            self.counts[label] = self.counts.get(label, 0) + 1
            mark = f"[{label}_{self.counts[label]}]"
            self.marks[value], self.by_mark[mark] = mark, value
        return self.marks[value]

    def put_back(self, text: str, *, in_json: bool = False) -> str:
        def value(match: re.Match[str]) -> str:
            known = self.by_mark.get(match[0])
            if known is None:
                return match[0]
            return json.dumps(known, ensure_ascii=False)[1:-1] if in_json else known

        return HIDDEN.sub(value, text) if self.by_mark else text

    def outside_marks(self, items: list[tuple[str, Found]], text: str) -> list[tuple[str, Found]]:
        """Without what is found in a mark of this request: the format CUST* also reads [CUST_1]."""
        if not self.by_mark or not items:
            return items
        marks = [match.span() for match in HIDDEN.finditer(text) if match[0] in self.by_mark]
        ends = [end for _start, end in marks]

        def is_in_a_mark(found: Found) -> bool:
            place = bisect_right(ends, found.start)
            return place < len(marks) and marks[place][0] <= found.start and found.end <= marks[place][1]

        return [item for item in items if not is_in_a_mark(item[1])] if marks else items


@dataclass
class Side:
    """The rules that read one side of the exchange, and what they did."""

    name: str
    rules: Rules
    used: set[str]

    def __post_init__(self) -> None:
        self.active = {
            name: (rule, getattr(rule, self.name))
            for name, rule in self.rules.items()
            if not isinstance(rule, SizeRule) and getattr(rule, self.name) != OFF
        }
        self.phrases = [
            word for rule, _action in self.active.values() if isinstance(rule, WordsRule) for word in rule.words
        ]
        self.labels = dict(_LABELS)
        # The rules of the user that do the same thing are read together: there can be many lines.
        own: dict[str, list[tuple[str, OwnRule]]] = {}
        for name, (rule, action) in self.active.items():
            if isinstance(rule, OwnRule):
                own.setdefault(action, []).append((name, rule))
                self.labels[rule.label] = f"a value of the rule '{rule.title}'"
        self._own: list[tuple[list[tuple[str, OwnRule]], Lines]] = [
            (rules, lines_of(tuple(rule.lines for _name, rule in rules))) for rules in own.values()
        ]

    def find(self, text: str, start: int = 0) -> list[tuple[str, Found]]:
        """What each rule finds, with the name of the rule.

        Raises:
            ProtectionError: a rule failed: the text must not go further.
        """
        items = []
        for name, (rule, _action) in self.active.items():
            if isinstance(rule, OwnRule):
                continue
            try:
                items += [(name, found) for found in rule.find(text, start)]
            except Exception as error:  # Whatever it is, the text was not checked.
                # Its message could hold the text.
                raise ProtectionError(f"The rule '{name}' failed ({type(error).__name__}).") from None
        return items + self._find_own(text, start)

    def _find_own(self, text: str, start: int) -> list[tuple[str, Found]]:
        items = []
        for rules, lines in self._own:
            try:
                values = lines.find(text, start)
            except Exception as error:
                raise ProtectionError(f"Your own rules failed ({type(error).__name__}).") from None
            for place, begin, end in values:
                name, rule = rules[place]
                items.append((name, Found(begin, end, rule.label)))
        return items

    def waits_from(self, text: str) -> int:
        """Where the text that is still coming must wait."""
        own_from = min((lines.waits_from(text) for _rules, lines in self._own), default=len(text))
        return held_from(text, self.phrases, own_from)

    def to_mask(self, items: Iterable[tuple[str, Found]]) -> list[Found]:
        """What must be hidden, in order and without overlap.

        Raises:
            Blocked: a rule refuses the text.
        """
        masked = []
        for name, found in items:
            action = self._use(name)
            if action == BLOCK:
                raise Blocked(self.own_message(name) or f"{_REFUSAL}the {self.name} holds {self.labels[found.label]}.")
            if action == MASK:
                masked.append(found)
        return _joined(masked)

    def refused(self, items: Iterable[tuple[str, Found]]) -> list[tuple[str, Found]]:
        """Those that must not go further."""
        return [(name, found) for name, found in items if self._use(name) == BLOCK]

    def _use(self, name: str) -> str:
        action = self.active[name][1]
        self.used.add(f"{name}:{action}:{self.name}")
        return action

    def own_message(self, name: str) -> str:
        """The words that the user chose for this refusal, if any."""
        rule = self.active[name][0]
        return rule.message if isinstance(rule, (WordsRule, OwnRule)) else ""


def _joined(found: Iterable[Found]) -> list[Found]:
    """Two values that overlap are hidden together, under the name of the first."""
    joined: list[Found] = []
    for item in sorted(found, key=lambda item: (item.start, -item.end)):
        if joined and item.start < joined[-1].end:
            last = joined[-1]
            joined[-1] = Found(last.start, max(last.end, item.end), last.label)
        else:
            joined.append(item)
    return joined


def _replaced(text: str, start: int, end: int, found: Iterable[Found], mark: Callable[[Found], str]) -> str:
    pieces = []
    for item in found:
        pieces += [text[start:item.start], mark(item)]
        start = item.end
    return "".join([*pieces, text[start:end]])


# --- The question ---

# What says how to read a message, and what is not text.
_NOT_TEXT = frozenset({
    "role", "type", "id", "tool_call_id", "name", "index", "image", "image_url", "input_image", "input_audio", "audio",
    "video", "video_url", "cache_control",
})


class QuestionGuard:
    """Checks every text of the messages: those of the user, and what the tools gave."""

    def __init__(self, side: Side, values: Values) -> None:
        self._side, self._values = side, values
        self.size = 0
        self._place = _ASKED
        self._own_messages: dict[str, None] = {}
        # The kinds of values that are refused, in order, for each place.
        self._refused: dict[str, dict[str, None]] = {}

    def messages(self, messages: Any) -> Any:
        """The messages of a conversation, once checked.

        Raises:
            Blocked, ProtectionError: the request must not reach the model.
        """
        if not isinstance(messages, list):
            return self.checked(messages)
        roles = [message.get("role") if isinstance(message, dict) else None for message in messages]
        asked = max((position for position, role in enumerate(roles) if role == "user"), default=0)
        checked = []
        for position, message in enumerate(messages):
            self._place = _place(roles[position], position - asked)
            checked.append(self._read(message))
        self._refuse()
        return checked

    def checked(self, content: Any) -> Any:
        """
        Raises:
            Blocked, ProtectionError: the request must not reach the model.
        """
        checked = self._read(content)
        self._refuse()
        return checked

    def _refuse(self) -> None:
        """Once everything is read: the user knows at once all that must be removed."""
        reasons = list(self._own_messages)
        if self._refused:
            held = (f"{place} {_listed([self._side.labels[label] for label in labels])}" for place, labels in self._refused.items())
            reasons.append(f"{_REFUSAL}{'; '.join(held)}.")
        if _EARLIER in self._refused:
            reasons.append("To go on, remove that message or start a new conversation.")
        if reasons:
            raise Blocked(" ".join(reasons))

    def _read(self, content: Any) -> Any:
        if isinstance(content, str):
            self.size += len(content)
            return checked_in_json(content, self._text) if self._side.active else content
        if isinstance(content, list):
            return [self._read(item) for item in content]
        if isinstance(content, dict):
            return {key: self._field(key, value) for key, value in content.items()}
        return content

    def _field(self, key: str, value: Any) -> Any:
        if key in _NOT_TEXT:
            return value
        if key == "arguments" and isinstance(value, dict):
            # Of a tool: any name can be there, even those that are not text elsewhere.
            return json.loads(self._read(json.dumps(value)))
        return self._read(value)

    def _text(self, text: str) -> str:
        items = self._side.find(text)
        refused = self._side.refused(items)
        for name, found in refused:
            message = self._side.own_message(name)
            if message:
                self._own_messages[message] = None
            else:
                self._refused.setdefault(self._place, {})[found.label] = None
        if refused:
            return text
        return _replaced(
            text, 0, len(text), self._side.to_mask(items),
            lambda item: self._values.hide(text[item.start:item.end], item.label),
        )


def _place(role: str | None, after_the_question: int) -> str:
    """Where a message is, for the user who must find it."""
    if role in ("system", "developer"):
        return _INSTRUCTIONS
    if after_the_question == 0:
        return _ASKED
    return _TOOL if role == "tool" and after_the_question > 0 else _EARLIER


def _listed(words: list[str]) -> str:
    return " and ".join([", ".join(words[:-1]), words[-1]]) if len(words) > 1 else words[0]


def checked_in_json(text: str, check: Callable[[str], str]) -> str:
    """A text that is JSON, as those of the tools, is read value by value: there, a new line is written ``\\n``."""
    if text.lstrip()[:1] not in ("{", "["):
        return check(text)
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return check(text)
    checked = _each_text(data, check)
    return text if checked == data else json.dumps(checked, ensure_ascii=False)


def _each_text(data: Any, check: Callable[[str], str]) -> Any:
    if isinstance(data, dict):
        return {check(key): _each_text(value, check) for key, value in data.items()}
    if isinstance(data, list):
        return [_each_text(value, check) for value in data]
    if isinstance(data, str):
        return check(data)
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        # A card number can be written without quotes.
        checked = check(str(data))
        return data if checked == str(data) else checked
    return data


# --- The answer ---


def check_sent_to_tool(side: Side, values: Values, arguments: str) -> str:
    """What the model sends to a tool. The hidden values stay hidden: a tool can take them out of the Mac.

    Raises:
        Blocked, ProtectionError: the answer must not reach the app.
    """

    def checked(text: str) -> str:
        found = side.to_mask(values.outside_marks(side.find(text), text))
        return _replaced(text, 0, len(text), found, _mark)

    return checked_in_json(arguments, checked) if side.active else arguments


def _mark(item: Found) -> str:
    return f"[{item.label}]"


class AnswerGuard:
    """Checks a text of the answer, in one or several pieces, and puts back the values of the question."""

    def __init__(self, side: Side, values: Values, *, in_json: bool = False) -> None:
        self._side, self._values, self._in_json = side, values, in_json
        # The text that waits, after a few characters already given.
        self._text, self._given = "", 0

    def feed(self, piece: str, *, last: bool = False) -> str:
        """The text that can be given. The start of a possible value waits for its end.

        Raises:
            Blocked, ProtectionError: the rest of the answer must not reach the app.
        """
        self._text += piece
        text, given = self._text, self._given
        end = len(text) if last else max(given, self._held_from(text))
        if end == given:
            return ""
        items = self._values.outside_marks(self._side.find(text, given), text)
        # Never cut a value, even of a shape that was not expected.
        while cut := [found.start for _name, found in items if found.start < end < found.end]:
            end = max(given, with_what_comes_before(text, min(cut)))
        found = self._side.to_mask(item for item in items if item[1].end <= end)
        shown = _replaced(text, given, end, found, _mark)
        kept = max(0, end - _CONTEXT)
        self._text, self._given = text[kept:], end - kept
        return self._values.put_back(shown, in_json=self._in_json)

    def _held_from(self, text: str) -> int:
        if self._side.active:
            return self._side.waits_from(text)
        mark = _START_OF_HIDDEN.search(text)
        return mark.start() if mark else len(text)
