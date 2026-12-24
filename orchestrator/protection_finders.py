"""Find the values that the protection rules look for in a text (MLX-186).

Every pattern reads a value of a limited shape, so that a long text cannot slow the gateway down.
``held_from`` says where a value may have started at the end of a text that is still coming.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

EMAIL, PHONE, IBAN, CARD, SOCIAL_SECURITY = "EMAIL", "PHONE", "IBAN", "CARD", "SOCIAL_SECURITY"
SECRET, WORD = "SECRET", "WORD"
PERSONAL_KINDS = (EMAIL, PHONE, IBAN, CARD, SOCIAL_SECURITY)
LABELS = (*PERSONAL_KINDS, SECRET, WORD)

# Between two groups of digits: a space, those of French typography, a dot, a hyphen.
_SPACES = " \u00a0\u202f"
_GAP = rf"[{_SPACES}.\-]"
# No value holds one of these: a text can be shown up to there.
_NEVER_IN_A_VALUE = "\"'`{}<>,;|"
_HOW_A_VALUE_IS_GIVEN = r"(?:(?:[:=]|is\b|est\b)[ ]{0,3})"
_SECRET_NAME = r"(?:pass(?:word|wd|phrase)|pwd|mdp|mot de passe|secret|token|api[_-]?key|access[_-]?key|private[_-]?key)"


@dataclass(frozen=True)
class Found:
    start: int
    end: int
    label: str


# Gives the end of the value that starts here, or None when it is not one.
_Check = Callable[[re.Match[str]], int | None]


def _whole(match: re.Match[str]) -> int:
    return match.end()


# --- Control digits ---


def _digits(text: str) -> str:
    return re.sub("[^0-9]", "", text)


def _card(match: re.Match[str]) -> int | None:
    total = 0
    for position, digit in enumerate(reversed(_digits(match[0]))):
        value = int(digit) * (1 + position % 2)
        total += value - 9 if value > 9 else value
    return match.end() if total % 10 == 0 else None


def _social_security(match: re.Match[str]) -> int | None:
    number = re.sub(_GAP, "", match[0]).upper()
    # Corsica: 2A and 2B count as 19 and 18.
    number, key = number[:-2].replace("2A", "19").replace("2B", "18"), int(number[-2:])
    return match.end() if key == 97 - int(number) % 97 else None


_IBAN_LENGTHS = {
    country: int(size)
    for size, countries in {
        "15": "NO", "16": "BE", "18": "DK FI FO GL NL", "19": "MK SI", "20": "AT BA EE KZ LT LU XK",
        "21": "CH HR LI LV", "22": "BG BH CR DE GB GE IE ME RS VA", "23": "AE GI IL IQ TL",
        "24": "AD CZ ES MD PK RO SA SE SK TN VG", "25": "PT ST", "26": "IS TR", "27": "FR GR IT MC MR SM",
        "28": "AL AZ BY CY DO GT HU LB PL SV", "29": "BR EG PS QA UA", "30": "JO KW MU", "31": "MT SC", "32": "LC",
    }.items()
    for country in countries.split()
}


def _iban(match: re.Match[str]) -> int | None:
    size = _IBAN_LENGTHS.get(match[0][:2].upper())
    places = [place for place, character in enumerate(match[0]) if character.isalnum()]
    if size is None or len(places) < size:
        return None
    end = places[size - 1] + 1
    if match[0][end:end + 1].isalnum():
        return None
    number = "".join(match[0][place] for place in places[:size]).upper()
    value = "".join(str(int(character, 36)) for character in number[4:] + number[:4])
    return match.start() + end if int(value) % 97 == 1 else None


# --- Personal data ---

_PERSONAL: dict[str, tuple[tuple[re.Pattern[str], _Check], ...]] = {
    # The address of a code repository is not that of a person.
    EMAIL: ((re.compile(
        r"(?<![A-Za-z0-9._%+-])(?!git@)[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]{1,63}\.){1,8}[A-Za-z]{2,24}"
    ), _whole),),
    PHONE: (
        (re.compile(rf"(?<![A-Za-z0-9_.,+-])0[1-9](?:{_GAP}?[0-9]{{2}}){{4}}(?![0-9A-Za-z_])"), _whole),
        (re.compile(rf"(?<![A-Za-z0-9_.,+-])(?:\+|00)[1-9](?:[{_SPACES}.()\-]{{0,2}}[0-9]){{7,14}}(?![0-9])"), _whole),
        (re.compile(rf"(?<![0-9])(?:\([0-9]{{3}}\)[{_SPACES}]?|(?<![A-Za-z0-9_.,+-])[0-9]{{3}}[.-])[0-9]{{3}}[.-][0-9]{{4}}(?![0-9])"), _whole),
    ),
    IBAN: (
        (re.compile(rf"(?<![A-Za-z0-9])[A-Z]{{2}}[0-9]{{2}}(?:{_GAP}?[A-Z0-9]){{11,30}}"), _iban),
        (re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{2}[0-9]{2}[A-Za-z0-9]{11,30}"), _iban),
    ),
    CARD: (
        (re.compile(r"(?<![0-9])[2-6][0-9]{12,18}(?![0-9])"), _card),
        (re.compile(rf"(?<![0-9])[2-6][0-9]{{3}}(?:{_GAP}[0-9]{{4}}){{3}}{_GAP}[0-9]{{3}}(?![0-9])"), _card),
        (re.compile(rf"(?<![0-9])[2-6][0-9]{{3}}(?:{_GAP}[0-9]{{4}}){{3}}(?![0-9])"), _card),
        (re.compile(rf"(?<![0-9])3[0-9]{{3}}{_GAP}[0-9]{{6}}{_GAP}[0-9]{{4,5}}(?![0-9])"), _card),
    ),
    SOCIAL_SECURITY: ((re.compile(
        rf"(?<![0-9])[123478]{_GAP}?[0-9]{{2}}{_GAP}?[0-9]{{2}}{_GAP}?(?:[0-9]{{2}}|2[ABab])"
        rf"{_GAP}?[0-9]{{3}}{_GAP}?[0-9]{{3}}{_GAP}?[0-9]{{2}}(?![0-9])"
    ), _social_security),),
}


def _search(pattern: re.Pattern[str], check: _Check, text: str, start: int, label: str) -> Iterator[Found]:
    while match := pattern.search(text, start):
        end = check(match)
        if end is None:
            # The real value may start inside this one.
            start = match.start() + 1
            continue
        yield Found(match.start(), end, label)
        start = end


def find_personal(text: str, start: int, kinds: Iterable[str], exceptions: Iterable[str]) -> Iterator[Found]:
    allowed = [_plain(exception) for exception in exceptions]
    for kind in kinds:
        for pattern, check in _PERSONAL[kind]:
            for found in _search(pattern, check, text, start, kind):
                value = _plain(text[found.start:found.end])
                # "@example.com" allows every address of this domain.
                if not any(value == item or (item.startswith("@") and value.endswith(item)) for item in allowed):
                    yield found


def _plain(value: str) -> str:
    return value.casefold() if "@" in value else re.sub(rf"{_GAP}|[()]", "", value).casefold()


# --- Secrets ---

_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]{0,30}PRIVATE KEY(?: BLOCK)?-----.*?(?:-----END [A-Z ]{0,40}-----|\Z)", re.DOTALL
)
_KNOWN_KEYS = tuple(re.compile(rf"(?<![A-Za-z0-9]){shape}") for shape in (
    r"sk-[A-Za-z0-9_-]{20,}", r"gh[oprsu]_[A-Za-z0-9]{30,}", r"github_pat_[A-Za-z0-9_]{30,}", r"glpat-[A-Za-z0-9_-]{20,}",
    r"(?:AKIA|ASIA)[A-Z0-9]{16}", r"xox[a-z]-[A-Za-z0-9-]{10,}", r"hf_[A-Za-z0-9]{30,}", r"AIza[A-Za-z0-9_-]{35}",
    r"npm_[A-Za-z0-9]{30,}", r"pypi-[A-Za-z0-9_-]{30,}", r"[prs]k_(?:live|test)_[A-Za-z0-9]{16,}",
    # Not after a hyphen: a text full of its first letters would be read again and again.
    r"(?<![_-])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}",
))
# What a secret written after its name can hold. An accent too: a person chooses it.
_IN_A_SECRET = r"[^\s\"'`{}<>,;|()\[\]]"
# The value alone is the secret, not its name.
_GIVEN_SECRET = re.compile(
    rf"{_SECRET_NAME}[\"']?[ ]{{0,3}}{_HOW_A_VALUE_IS_GIVEN}[\"']?(?P<value>{_IN_A_SECRET}{{6,}})", re.IGNORECASE
)
_SECRET_IN_ADDRESS = re.compile(r"://[A-Za-z0-9._~%!$&*+=-]{1,64}:(?P<value>[A-Za-z0-9._~%!$&*+=:-]{3,})@")


def find_secrets(text: str, start: int, formats: Iterable[re.Pattern[str]]) -> Iterator[Found]:
    for pattern in _KNOWN_KEYS:
        for match in pattern.finditer(text, start):
            # Without a digit, it is a name: sk-learn-...
            if any(map(str.isdigit, match[0])):
                yield Found(match.start(), match.end(), SECRET)
    for pattern in (_PRIVATE_KEY, *formats):
        yield from _search(pattern, _whole, text, start, SECRET)
    for match in _GIVEN_SECRET.finditer(text, start):
        if _looks_secret(match):
            yield Found(match.start("value"), match.end("value"), SECRET)
    for match in _SECRET_IN_ADDRESS.finditer(text, start):
        yield Found(match.start("value"), match.end("value"), SECRET)


def _looks_secret(match: re.Match[str]) -> bool:
    """With a digit, or it would be a word of a text or of a program. A password alone can be a number."""
    value = match["value"]
    is_password = match[0][0] in "pPmM" and not match[0].casefold().startswith("private")
    return any(map(str.isdigit, value)) and (is_password or any(map(str.isalpha, value)))


_IN_A_FORMAT = re.compile(r"[A-Za-z0-9_./:+=*#-]+")


def check_format(shape: str, longest: int, *, digits_are_enough: bool = False) -> None:
    """
    Raises:
        ValueError: with a message for the user.
    """
    if not _IN_A_FORMAT.fullmatch(shape):
        raise ValueError(f"The format '{shape[:40]}' can only have letters, digits and the signs _ . / : + = - # *, without spaces.")
    if len(shape) > longest:
        raise ValueError(f"The format '{shape[:40]}' can have {longest} characters at most.")
    if shape.count("*") > 1:
        raise ValueError(f"The format '{shape[:40]}' can have one * only.")
    has_digits = digits_are_enough and shape.count("#") >= 3
    if len(re.sub(r"[*#]", "", shape)) < 2 and not has_digits:
        or_digits = ", or 3 #" if digits_are_enough else ""
        raise ValueError(f"The format '{shape[:40]}' would find too many things: write at least 2 fixed characters{or_digits}.")


def own_format(shape: str) -> re.Pattern[str]:
    """``#`` is one digit, ``*`` some letters, digits, hyphens or underscores. The rest is read as it is.

    Raises:
        ValueError: with a message for the user.
    """
    if len(shape) < 4:
        raise ValueError(f"The format '{shape}' must have at least 4 characters.")
    check_format(shape, 100)
    parts = (
        "[0-9]" if character == "#" else "[A-Za-z0-9_-]{1,200}" if character == "*" else re.escape(character)
        for character in shape
    )
    return re.compile(rf"(?<![A-Za-z0-9]){''.join(parts)}(?![A-Za-z0-9])")


# --- Words ---


def word_pattern(words: Iterable[str]) -> re.Pattern[str] | None:
    """Whole words, in capitals or not. The longest first: it holds the others."""
    shapes = [re.escape(word) for word in sorted(words, key=len, reverse=True)]
    return re.compile(rf"(?<!\w)(?:{'|'.join(shapes)})(?!\w)", re.IGNORECASE) if shapes else None


def find_words(text: str, start: int, pattern: re.Pattern[str] | None) -> Iterator[Found]:
    if pattern is not None:
        yield from _search(pattern, _whole, text, start, WORD)


# --- A text that is still coming ---

_LATEST_SECRET_NAME = re.compile(rf"{_SECRET_NAME}[\"']?[ ]{{0,3}}{_HOW_A_VALUE_IS_GIVEN}?[\"']?{_IN_A_SECRET}*\Z", re.IGNORECASE)
_KEY_BLOCK, _END_OF_BLOCK = "-----BEGIN", re.compile(r"-----END [A-Z ]{0,40}-----")
_SHORT_CAPITALS = re.compile(r"[A-Z]{1,4}")
# How far back the name of a secret is looked for.
_NAME_REACH = 500


def held_from(text: str, phrases: Iterable[str], own_from: int) -> int:
    """Where the text must wait: a value, or one of ``phrases``, may have started there, or at ``own_from``."""
    held = min(own_from, len(text) - max(_size_of_start(text, phrase) for phrase in ("mot de passe", *phrases)))
    block = text.rfind(_KEY_BLOCK)
    if block >= 0 and not _END_OF_BLOCK.search(text, block):
        held = min(held, block)
    return with_what_comes_before(text, held)


def with_what_comes_before(text: str, held: int) -> int:
    """The same place, or earlier: what waits can be the end of a value, or follow the name of a secret."""
    while True:
        start = _latest_words(text, held)
        named = _LATEST_SECRET_NAME.search(text, max(0, start - _NAME_REACH), start)
        start = named.start() if named else start
        if start == held:
            return held
        held = start


def _latest_words(text: str, end: int) -> int:
    """The start of the last word, or of the groups of digits and capitals before it, as in an IBAN."""
    start = _word_start(text, end)
    while True:
        end = start
        while end and text[end - 1] in _SPACES:
            end -= 1
        before = _word_start(text, end)
        word = text[before:end]
        if before == end or not (any(map(str.isdigit, word)) or _SHORT_CAPITALS.fullmatch(word)):
            return start
        start = before


def _word_start(text: str, end: int) -> int:
    while end and "!" <= text[end - 1] <= "~" and text[end - 1] not in _NEVER_IN_A_VALUE:
        end -= 1
    return end


def _size_of_start(text: str, phrase: str) -> int:
    """How many of the last characters are the start of this phrase."""
    wanted = phrase.casefold()
    for size in range(min(len(phrase), len(text)), 0, -1):
        if text[-size:].casefold() == wanted[:size]:
            return size
    return 0
