"""Find thousands of words and formats in one reading of a text (MLX-209).

One regular expression for each line would read the text thousands of times, and a text made for it could
block the gateway. Here a set of places in the text is one large number: bit 5 is the place 5. The lines share
a tree of their first characters, and each character of the tree keeps the places where the text still follows
the line. The time depends on the size of the text and of the lines, never on how the text is written.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from os.path import commonprefix
from typing import Any

import numpy as np

# In a format: one digit, and a run of letters, digits, hyphens or underscores.
DIGIT, RUN = "#", "*"
_WORD = re.compile(r"\w")
_NOT_ONE = re.compile("[^1]")
# How many characters of a line are looked for together.
_BLOCK = 4
# The memory that the places kept in each table can take, in bits: 50 MB.
_MOST_KEPT = 400_000_000
# A question can also be thousands of short texts, as the values of a tool.
_SHORT = 500


@dataclass
class _Branch:
    """The lines that start in the same way, up to here."""

    # The next characters, by the first of them.
    following: dict[str, tuple[str, _Branch]] = field(default_factory=dict)
    # The rules that have a line that ends here.
    owners: tuple[int, ...] = ()


def _tree(lines: Iterable[tuple[str, int]], breaks: str) -> _Branch:
    """``breaks``: a character that is always alone between two branches."""
    groups: dict[str, list[tuple[str, int]]] = {}
    owners = set()
    for line, owner in lines:
        if line:
            groups.setdefault(line[0], []).append((line, owner))
        else:
            owners.add(owner)
    branch = _Branch(owners=tuple(sorted(owners)))
    for first, group in groups.items():
        same = commonprefix([line for line, _owner in group])
        if breaks and breaks in same:
            same = same[:same.index(breaks) or 1]
        branch.following[first] = (same, _tree([(line[len(same):], owner) for line, owner in group], breaks))
    return branch


class _Places:
    """The places of a text, as large numbers."""

    def __init__(self, text: str, start: int, *, is_format: bool) -> None:
        self.is_format = is_format
        self._codes = np.frombuffer(text.encode("utf-32-le", "surrogatepass"), "<u4")
        self._characters: dict[str, int] = {}
        # The same places are asked again and again: by the lines that look alike.
        self._further: dict[tuple[str, int], int] = {}
        self._blocks: dict[tuple[str, int], int] = {}
        self._before: dict[int, int] = {}
        self.size = len(text)
        self.present = set(text)
        if is_format:
            digits, letters = self._between("09"), self._between("AZ") | self._between("az")
            self._characters[DIGIT] = _number(digits)
            inside = _number(digits | letters)
            self.in_a_run = inside | self.of("-") | self.of("_")
            self.present |= {DIGIT, RUN}
        else:
            # "1" is a character of a word too.
            inside = int(_NOT_ONE.sub("0", _WORD.sub("1", text[::-1])) or "0", 2)
        self.can_start = ((1 << self.size) - 1) & ~(inside << 1) & ~((1 << start) - 1)
        self.can_end = ((1 << self.size + 1) - 1) & ~inside

    def _between(self, ends: str) -> np.ndarray:
        return (self._codes >= ord(ends[0])) & (self._codes <= ord(ends[1]))

    def of(self, character: str) -> int:
        if character not in self._characters:
            self._characters[character] = _number(self._codes == ord(character))
        return self._characters[character]

    def follow(self, live: int, piece: str, depth: int) -> int:
        """Those of the ``live`` places where the text has ``piece``, ``depth`` characters further."""
        place = 0
        while live and place < len(piece):
            end = place + _BLOCK - (depth + place) % _BLOCK
            live &= self._block(piece[place:end], depth + place)
            place = end
        return live

    def _block(self, block: str, depth: int) -> int:
        """Where the text has these characters, ``depth`` characters further."""
        known = self._blocks.get((block, depth))
        if known is None:
            known = -1
            for place, character in enumerate(block, depth):
                known &= self._character(character, place)
            self._keep(self._blocks, (block, depth), known)
        return known

    def _character(self, character: str, depth: int) -> int:
        known = self._further.get((character, depth))
        if known is None:
            known = self.of(character) >> depth
            self._keep(self._further, (character, depth), known)
        return known

    def _keep(self, table: dict[Any, int], key: Any, places: int) -> None:
        if len(table) * self.size < _MOST_KEPT:
            table[key] = places

    @cached_property
    def _long_runs(self) -> list[int]:
        """Where a run goes on for 1, 2, 4, 8... characters."""
        runs, size = [self.in_a_run], 1
        while longer := runs[-1] & (runs[-1] >> size):
            runs.append(longer)
            size *= 2
        return runs

    def run_after(self, places: int) -> int:
        """The places, and those that a run reaches from them. Adding carries a bit to the end of its run."""
        return (((places & self.in_a_run) + self.in_a_run) ^ self.in_a_run) | places

    def run_before(self, places: int) -> int:
        """The characters of a run that leads to one of the places."""
        reached = self._before.get(places)
        if reached is None:
            reached = (places >> 1) & self.in_a_run
            for power, runs in enumerate(self._long_runs):
                reached |= (reached >> (1 << power)) & runs
            self._keep(self._before, places, reached)
        return reached


def _number(flags: np.ndarray) -> int:
    return int.from_bytes(np.packbits(flags, bitorder="little").tobytes(), "little")


def _bits(number: int, size: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(number.to_bytes(size // 8 + 1, "little"), np.uint8), bitorder="little")


def _ends_one_by_one(begins: int, inside: int, _size: int) -> Iterator[tuple[int, int]]:
    """Each start with the first place after it that is not inside a value. For a short text."""
    while begins:
        begin = (begins & -begins).bit_length()
        after = ~(inside >> begin)
        yield begin - 1, begin + (after & -after).bit_length() - 1
        begins &= begins - 1


def _ends_together(begins: int, inside: int, size: int) -> Iterator[tuple[int, int]]:
    """The same, for a long text."""
    starts = np.flatnonzero(_bits(begins, size))
    outside = np.flatnonzero(_bits(inside, size) == 0)
    return zip(starts.tolist(), outside[np.searchsorted(outside, starts, "right")].tolist(), strict=True)


def _spread(places: int, size: int) -> int:
    """Each place, and those after it: ``size`` in all."""
    done = 1
    while done < size:
        step = min(done, size - done)
        places |= places << step
        done += step
    return places if size else 0


class _Found:
    """What a reading found: where a value starts, and the characters that follow the first one of a value."""

    def __init__(self) -> None:
        self.starts: dict[int, int] = {}
        self.by_length: dict[int, int] = {}
        self.inside = 0

    def add(self, owner: int, places: int, length: int) -> None:
        self.starts[owner] = self.starts.get(owner, 0) | places
        self.by_length[length] = self.by_length.get(length, 0) | places

    def add_inside(self) -> None:
        for length, places in self.by_length.items():
            self.inside |= _spread(places << 1, length - 1)


def _read(branch: _Branch, places: _Places, live: int, depth: int, found: _Found) -> None:
    """``live``: where the text has the ``depth`` characters that lead to this branch."""
    if branch.owners and (ended := live & (places.can_end >> depth)):
        for owner in branch.owners:
            found.add(owner, ended, depth)
    for first in branch.following.keys() & places.present:
        piece, then = branch.following[first]
        if piece == RUN and places.is_format:
            _read_run(then, places, live, depth, found)
        elif further := places.follow(live, piece, depth):
            _read(then, places, further, depth + len(piece), found)


def _read_run(branch: _Branch, places: _Places, live: int, depth: int, found: _Found) -> None:
    """The same, for the lines that go on with ``*``."""
    firsts = (live << depth) & places.in_a_run
    if not firsts:
        return
    after = _Found()
    _read(branch, places, places.run_after(firsts << 1), 0, after)
    for owner, reached in after.starts.items():
        before = places.run_before(reached)
        right = firsts & before
        found.starts[owner] = found.starts.get(owner, 0) | (right >> depth)
        # The end of what comes before the run, then the run itself.
        found.inside |= _spread(right >> depth << 1, depth)
        found.inside |= places.run_after(right if depth else right << 1) & before
    for length, reached in after.by_length.items():
        found.inside |= _spread(reached, length)


class Lines:
    """The words and the formats of some rules, ready to read texts."""

    def __init__(self, rules: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]) -> None:
        words = [(_plain(word), owner) for owner, (words, _formats) in enumerate(rules) for word in words]
        formats = [(shape, owner) for owner, (_words, formats) in enumerate(rules) for shape in formats]
        self._words, self._formats = _tree(words, ""), _tree(formats, RUN)
        self._longest_word = max((len(word) for word, _owner in words), default=0)

    def find(self, text: str, start: int = 0) -> list[tuple[int, int, int]]:
        """Each value as (its rule, its start, its end), from ``start``. Values that overlap make one.

        A rule whose values all belong to those of the rules before it gives one of them, to say that it acted.
        """
        found = _Found()
        for branch, read, is_format in ((self._words, _plain(text), False), (self._formats, text, True)):
            if branch.following and start < len(text):
                places = _Places(read, start, is_format=is_format)
                _read(branch, places, places.can_start, 0, found)
        if not found.starts:
            return []
        found.add_inside()
        ends_after = _ends_one_by_one if len(text) < _SHORT else _ends_together
        values, left = [], ~found.inside
        for owner, starts in sorted(found.starts.items()):
            own = starts & left or starts & -starts
            left &= ~starts
            values += [(owner, begin, end) for begin, end in ends_after(own, found.inside, len(text))]
        return values

    def waits_from(self, text: str) -> int:
        """Where a word may have started at the end of a text that is still coming. A format has no space:
        the last word of the text always waits."""
        read = _plain(text)
        for start in range(max(0, len(text) - self._longest_word), len(text)):
            if not (start and _WORD.match(read, start - 1)) and self._can_go_on(read, start):
                return start
        return len(text)

    def _can_go_on(self, text: str, place: int) -> bool:
        branch = self._words
        while place < len(text):
            piece, branch = branch.following.get(text[place], ("", branch))
            if not piece or not piece.startswith(text[place:place + len(piece)]):
                return False
            place += len(piece)
        return True


def _plain(text: str) -> str:
    """Without capitals, and of the same length: a place in one is a place in the other."""
    lower = text.lower()
    if len(lower) != len(text):
        lower = "".join(small if len(small := character.lower()) == 1 else character for character in text)
    # The Greek letter that changes at the end of a word.
    return lower.replace("\u03c2", "\u03c3")


@lru_cache(maxsize=32)
def lines_of(rules: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]) -> Lines:
    """The words and formats of each rule. Kept for the next requests: they hold no text."""
    return Lines(rules)
