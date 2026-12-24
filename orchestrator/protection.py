"""The protection rules: what the user can adjust, once for all the models (MLX-186).

``data/protection.json`` holds the settings. Each name of a model says which rules it follows, in its
own configuration: see ``GatewayTarget.rules``. A file that cannot be read never means "no rule".
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields
from functools import cached_property
from pathlib import Path
from typing import Any

from django.conf import settings

from mlx_orchestrator.user_settings import write_settings_file
from orchestrator import protection_finders as finders
from orchestrator.protection_finders import Found

PERSONAL, SECRETS, WORDS, SIZE = "personal", "secrets", "words", "size"
# "off": this side is not read.
OFF, WARN, MASK, BLOCK = "off", "warn", "mask", "block"
ACTIONS = (OFF, WARN, MASK, BLOCK)
MOST_ITEMS = 200
LONGEST_ITEM = 100
LONGEST_MESSAGE = 300
LONGEST_REQUEST = 10_000_000


class ProtectionError(Exception):
    """The rules cannot be applied. Its message holds no text of a request."""


@dataclass(frozen=True)
class PersonalRule:
    question: str = MASK
    answer: str = OFF
    kinds: tuple[str, ...] = finders.PERSONAL_KINDS
    exceptions: tuple[str, ...] = ()

    def find(self, text: str, start: int = 0) -> Iterator[Found]:
        return finders.find_personal(text, start, self.kinds, self.exceptions)


@dataclass(frozen=True)
class SecretsRule:
    question: str = MASK
    answer: str = OFF
    formats: tuple[str, ...] = ()

    @cached_property
    def _patterns(self) -> list[re.Pattern[str]]:
        return [finders.own_format(shape) for shape in self.formats]

    def find(self, text: str, start: int = 0) -> Iterator[Found]:
        return finders.find_secrets(text, start, self._patterns)


@dataclass(frozen=True)
class WordsRule:
    question: str = BLOCK
    answer: str = BLOCK
    words: tuple[str, ...] = ()
    # What the app receives. Empty: the message of Nadir.
    message: str = ""

    @cached_property
    def _pattern(self) -> re.Pattern[str] | None:
        return finders.word_pattern(self.words)

    def find(self, text: str, start: int = 0) -> Iterator[Found]:
        return finders.find_words(text, start, self._pattern)


@dataclass(frozen=True)
class SizeRule:
    """Only for the question. In characters: Nadir counts them without the model."""

    question: str = BLOCK
    limit: int = 200_000


Rule = PersonalRule | SecretsRule | WordsRule | SizeRule
RULES: dict[str, type[Rule]] = {PERSONAL: PersonalRule, SECRETS: SecretsRule, WORDS: WordsRule, SIZE: SizeRule}
Rules = dict[str, Rule]


# --- What the user writes ---


def checked_rule(name: str, given: dict[str, Any]) -> Rule:
    """A rule from a form or from the file. What is not given keeps its usual value.

    Raises:
        ValueError: with a message for the user.
    """
    kind = RULES[name]
    known = {field.name: field.default for field in fields(kind)}
    unknown = sorted(set(given) - set(known))
    if unknown:
        raise ValueError(f"Unknown setting: {unknown[0][:40]}.")
    values = {**known, **given}
    checked = {field: _CHECKS[field](name, value) for field, value in values.items()}
    return kind(**checked)


def _action(name: str, value: Any) -> str:
    choices = tuple(action for action in ACTIONS if action != MASK) if name == SIZE else ACTIONS
    if value not in choices:
        raise ValueError(f"Choose from: {', '.join(choices)}.")
    return value


def _kinds(_name: str, value: Any) -> tuple[str, ...]:
    given = _texts(_name, value)
    if set(given) - set(finders.PERSONAL_KINDS):
        raise ValueError("Unknown kind of personal data.")
    return tuple(kind for kind in finders.PERSONAL_KINDS if kind in given)


def _texts(_name: str, value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
        raise ValueError("This setting must be a list of texts.")
    texts = tuple(dict.fromkeys(" ".join(item.split()) for item in value if item.strip()))
    if len(texts) > MOST_ITEMS:
        raise ValueError(f"A list can have {MOST_ITEMS} lines at most.")
    if any(len(text) > LONGEST_ITEM for text in texts):
        raise ValueError(f"A line can have {LONGEST_ITEM} characters at most.")
    return texts


def _formats(name: str, value: Any) -> tuple[str, ...]:
    shapes = _texts(name, value)
    for shape in shapes:
        finders.own_format(shape)
    return shapes


def _message(_name: str, value: Any) -> str:
    if not isinstance(value, str) or len(value) > LONGEST_MESSAGE:
        raise ValueError(f"The message can have {LONGEST_MESSAGE} characters at most.")
    return value.strip()


def _limit(_name: str, value: Any) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = 0
    if isinstance(value, bool) or not 1 <= limit <= LONGEST_REQUEST:
        raise ValueError(f"The limit must be a number from 1 to {LONGEST_REQUEST}.")
    return limit


_CHECKS = {
    "question": _action, "answer": _action, "kinds": _kinds, "exceptions": _texts,
    "formats": _formats, "words": _texts, "message": _message, "limit": _limit,
}


def checked_names(value: Any) -> list[str]:
    """The rules that a name of a model follows, always in the same order.

    Raises:
        ValueError: with a message for the user.
    """
    if not isinstance(value, (list, tuple)) or not all(isinstance(name, str) for name in value):
        raise ValueError("The protection rules of a model must be a list.")
    if set(value) - set(RULES):
        raise ValueError(f"Unknown protection rule. Choose from: {', '.join(RULES)}.")
    return [name for name in RULES if name in value]


# --- The file ---


def _file() -> Path:
    return Path(settings.NADIR_HOME) / "data" / "protection.json"


@dataclass
class _Kept:
    """The last file read, so that a request does not read it again."""

    stamp: tuple[str, int, int] | None = None
    rules: Rules | None = None


_kept = _Kept()


def protection_rules() -> Rules:
    """All the rules, with the settings of the user.

    Raises:
        ProtectionError: the file cannot be read, or holds something wrong.
    """
    path = _file()
    try:
        state = path.stat()
        stamp = (str(path), state.st_mtime_ns, state.st_size)
        if _kept.rules is None or _kept.stamp != stamp:
            rules = _read(json.loads(path.read_text(encoding="utf-8")))
            _kept.rules, _kept.stamp = rules, stamp
        return _kept.rules
    except FileNotFoundError:
        return _read({})
    except (OSError, ValueError, TypeError, AttributeError) as error:
        raise ProtectionError(f"The settings of the protection rules cannot be read ({type(error).__name__}).") from None


def _read(stored: dict[str, Any]) -> Rules:
    return {name: checked_rule(name, stored.get(name, {})) for name in RULES}


def save_rule(name: str, given: dict[str, Any]) -> None:
    """Replace the settings of one rule. The next request uses them.

    Raises:
        ValueError: with a message for the user.
        ProtectionError: the others cannot be read: they would be lost.
    """
    rules = {**protection_rules(), name: checked_rule(name, given)}
    write_settings_file({key: asdict(rule) for key, rule in rules.items()}, _file())


def try_rules(rules: Rules, text: str) -> list[tuple[str, Found]]:
    """What the rules find in a text, whatever their action, in order and without overlap.

    Raises:
        ProtectionError: a rule failed.
    """
    items = []
    for name, rule in rules.items():
        if isinstance(rule, SizeRule):
            continue
        try:
            items += [(name, found) for found in rule.find(text)]
        except Exception as error:
            raise ProtectionError(f"The rule '{name}' failed ({type(error).__name__}).") from None
    shown: list[tuple[str, Found]] = []
    for name, found in sorted(items, key=lambda item: (item[1].start, -item[1].end)):
        if shown and found.start < shown[-1][1].end:
            last_name, last = shown[-1]
            shown[-1] = (last_name, Found(last.start, max(last.end, found.end), last.label))
        else:
            shown.append((name, found))
    return shown


# --- The names of the models ---


def keep_protection(items: Any, before: list[dict[str, Any]], of_the_model: list[str]) -> Any:
    """The specialized models of a form, with the rules that each one had.

    A form does not send them, so that it cannot drop them. ``was`` gives the former name of a renamed
    one. A new one follows the rules of its model: a protected model does not get a way around them.
    """
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        return items  # Refused later, with its message.
    known = {str(item["name"]).casefold(): item.get("protection") or [] for item in before}

    def rules_of(item: dict[str, Any]) -> list[str]:
        name = str(item.get("was") or item.get("name") or "").strip().casefold()
        return known.get(name, of_the_model)

    return [{**item, "protection": rules_of(item)} for item in items]


def keep_names(config: dict[str, Any], stored: dict[str, Any] | None) -> dict[str, Any]:
    """New options of a server, with the specialized models and the rules that they do not mention."""
    stored = stored or {}
    kept = {"specialized": stored.get("specialized"), **config}
    return {**kept, "protection": stored.get("protection")} if stored.get("protection") else kept
