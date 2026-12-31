"""The text of a speech, as Kokoro reads it best: short phrases, silences, and no Markdown (MLX-315)."""

from __future__ import annotations

import re

import numpy as np

LONGEST_PAUSE = 10.0
# The authors of Kokoro advise 100 to 200 sounds at a time: the voice hurries above.
_LONGEST_PHRASE = 200
# The silences that the voice makes by itself, in seconds.
_AFTER_A_SENTENCE = 0.3
_AFTER_A_LINE = 0.7
_PAUSE = re.compile(r"\[pause:(\d{1,4}(?:\.\d{1,3})?)s\]", re.IGNORECASE)
# "M. Dupont" is not the end of a sentence.
_END_OF_SENTENCE = re.compile(r"(?<=[.!?…;])(?<!\bM\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bDr\.)\s+|(?<=[。！？；])")
_MARKDOWN = (
    (re.compile(r"^[ \t]*```.*$", re.MULTILINE), ""),
    # A line, or the one under the titles of a table.
    (re.compile(r"^[ \t|:*_=-]{3,}$", re.MULTILINE), ""),
    (re.compile(r"^[ \t]*(?:#{1,6}[ \t]+|>[ \t]?|[-+*•][ \t]+)+", re.MULTILINE), ""),
    # A link or an image keeps its words. [word](/sounds/) is how a pronunciation is given: it stays.
    (re.compile(r"!?\[([^\[\]\n]*)\]\((?!/[^)\n]*[^\x00-\x7f])[^()\n]*\)"), r"\1"),
    (re.compile(r"^[ \t]*\||\|[ \t]*$", re.MULTILINE), ""),
    (re.compile(r" \| "), ", "),
    (re.compile(r"\*{2,}|~~|`|(?<!\w)(?:\*|_+)(?=\S)|(?<=\S)(?:\*|_+)(?!\w)"), ""),
)
# A sound under this level is a silence. A little of it is kept around the words.
_SILENCE = 0.01
_MARGIN = 0.03


def without_markdown(text: str) -> str:
    for sign, words in _MARKDOWN:
        text = sign.sub(words, text)
    return text


def _phrases_of_line(line: str) -> list[str]:
    phrases: list[str] = []
    for sentence in _END_OF_SENTENCE.split(line.strip()):
        if phrases and len(phrases[-1]) + len(sentence) < _LONGEST_PHRASE:
            phrases[-1] = f"{phrases[-1]} {sentence}"
        else:
            phrases.append(sentence)
    return [phrase for phrase in phrases if re.search(r"\w", phrase)]


def phrases_of(text: str, speed: float = 1.0) -> list[tuple[float, str]]:
    """Each phrase to read, after the seconds of silence that come before it. The last one can be empty."""
    phrases: list[tuple[float, str]] = []
    pause: float | None = None
    for position, block in enumerate(_PAUSE.split(without_markdown(text))):
        if position % 2:
            pause = min((pause or 0) + float(block), LONGEST_PAUSE)
            continue
        for line in block.splitlines():
            for rank, phrase in enumerate(_phrases_of_line(line)):
                usual = (_AFTER_A_SENTENCE if rank else _AFTER_A_LINE) / speed if phrases else 0.0
                phrases.append((usual if pause is None else pause, phrase))
                pause = None
    if phrases and pause:
        phrases.append((pause, ""))
    return phrases


def trim_silence(sound: np.ndarray, rate: int, *, start: bool, end: bool) -> np.ndarray:
    """The sound without the silence of its edges: each phrase of Kokoro has 0.4 second of it on both sides."""
    loud = np.flatnonzero(np.abs(sound) > _SILENCE)
    if not loud.size:
        return sound
    margin = int(_MARGIN * rate)
    first = max(int(loud[0]) - margin, 0) if start else 0
    last = int(loud[-1]) + margin if end else len(sound)
    return sound[first:last]
