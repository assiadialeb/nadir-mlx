"""The copy of a chat for the monitoring tool of the user (MLX-202).

It is made beside the request, which does not change, and only for the names that the user chose. Everything that is
not known to be a text of the conversation stays here: images, files, reasoning, instructions of Nadir. Personal data
and secrets are always hidden, then the rules of the model apply. When anything fails, no text leaves.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator, Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any

from fastapi.responses import StreamingResponse
from starlette.responses import Response

from orchestrator import monitoring
from orchestrator.gateway.identity import NameGuard
from orchestrator.gateway.protocol.chat_sse import ToolCallAccumulator
from orchestrator.gateway.request_timing import get_active_collector
from orchestrator.gateway.router import GatewayTarget
from orchestrator.gateway.services.chat_stop import first_choice
from orchestrator.gateway.text_guard import ANSWER, HIDDEN, QUESTION, Side, checked_in_json
from orchestrator.monitoring_names import LONGEST_TEXT, Agreement
from orchestrator.protection import MASK, PERSONAL, SECRETS, PersonalRule, Rules, protection_rules
from orchestrator.protection_finders import WORD

logger = logging.getLogger(__name__)

CONVERSATION_HEADER = "x-nadir-conversation-id"
_LONGEST_CONVERSATION_ID = 200
_ROLES = ("system", "developer", "user", "assistant", "tool")

INPUT = "gen_ai.input.messages"
OUTPUT = "gen_ai.output.messages"
CONVERSATION = "gen_ai.conversation.id"
CUT = "nadir.texts_cut"


@dataclass
class _Said:
    """A message. ``unsent`` holds the texts that stay here, but whose private values can be said again elsewhere."""

    role: str
    text: str = ""
    # Identifier, name and arguments of each call of a tool.
    calls: list[tuple[str, str, str]] = field(default_factory=list)
    # The call that this message answers.
    result_of: str = ""
    unsent: list[str] = field(default_factory=list)


@dataclass
class TextCopy:
    """What was said in one request, as it came. ``attributes`` gives what can leave."""

    target: GatewayTarget
    question: list[_Said]
    # One for each tool that receives these texts.
    agreements: tuple[Agreement, ...]
    conversation: str = ""
    # The marks that the model read in place of the private values of the question.
    marks: dict[str, str] = field(default_factory=dict)
    _pieces: list[str] = field(default_factory=list)
    _calls: ToolCallAccumulator = field(default_factory=ToolCallAccumulator)
    _answers: list[_Said] = field(default_factory=list)

    # --- The answer, as the engine writes it ---

    def follow_answer(self, response: Response) -> None:
        """Note the answer while it passes, without changing it."""
        if isinstance(response, StreamingResponse):
            response.body_iterator = self._followed(response.body_iterator)
            return
        try:
            choices = json.loads(response.body).get("choices")
        except (ValueError, AttributeError):
            return
        self._answers = [_message(choice.get("message"), "assistant") for choice in _dicts(choices)]

    async def _followed(self, chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
        rest = b""
        try:
            async for chunk in chunks:
                *lines, rest = (rest + chunk).split(b"\n")
                for line in lines:
                    self._note(line)
                yield chunk
            self._note(rest)
        finally:
            close = getattr(chunks, "aclose", None)
            if close is not None:
                await close()

    def _note(self, line: bytes) -> None:
        delta = (first_choice(line)[1] or {}).get("delta")
        if not isinstance(delta, dict):
            return
        if isinstance(delta.get("content"), str):
            self._pieces.append(delta["content"])
        if isinstance(delta.get("tool_calls"), list):
            self._calls.ingest(delta["tool_calls"])

    def _said_back(self) -> list[_Said]:
        text, calls = _REASONING.sub("", "".join(self._pieces)), _calls(self._calls.completed_calls())
        return self._answers or ([_Said("assistant", text, calls)] if text or calls else [])

    # --- What leaves ---

    def attributes(self) -> dict[str, str | bool]:
        """
        Raises:
            Blocked, ProtectionError: nothing of this text can leave.
        """
        cleaner = _Cleaner(self.target, self.marks)
        question, answer = cleaner.read(self.question, self._said_back(), self.conversation)
        sent_question, is_question_cut = _limited(question, cleaner)
        sent_answer, is_answer_cut = _limited(answer, cleaner)
        return {
            INPUT: _written(sent_question),
            **({OUTPUT: _written(sent_answer)} if sent_answer else {}),
            **({CONVERSATION: self.conversation} if cleaner.is_plain(self.conversation) else {}),
            **({CUT: True} if is_question_cut or is_answer_cut else {}),
        }


def follow_texts(target: GatewayTarget, chat: dict[str, Any], headers: Any) -> TextCopy | None:
    """Start the copy of a request. None when only its measures can leave, which is the usual case."""
    collector, special = get_active_collector(), target.special.name if target.special else ""
    asked = (Agreement(target.instance_id, special, tool.url, tool.id) for tool in monitoring.active_connections())
    agreements = tuple(agreement for agreement in asked if agreement.is_given())
    if collector is None or not agreements:
        return None
    messages = [_message(message, "") for message in _dicts(chat.get("messages"))]
    collector.texts = TextCopy(target, messages, agreements, _conversation(headers.get(CONVERSATION_HEADER)))
    return collector.texts


def _conversation(given: str | None) -> str:
    value = (given or "").strip()
    return value if len(value) <= _LONGEST_CONVERSATION_ID and value.isascii() and value.isprintable() else ""


# --- Reading a message: what is not known here is not copied ---


def _dicts(items: Any) -> list[dict[str, Any]]:
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


# Some engines leave the reasoning in the answer. Its start can be missing.
_REASONING = re.compile(r"(?:<think>|\A).*?</think>\s*|<think>.*\Z", re.DOTALL)


def _message(message: Any, role: str) -> _Said:
    message = message if isinstance(message, dict) else {}
    given = message.get("role")
    role = role or (given if given in _ROLES else "user")
    text, documents = _without_documents("".join(_texts(message.get("content"))))
    if role == "assistant":
        text = _REASONING.sub("", text)
    return _Said(
        role, text, _calls(message.get("tool_calls")),
        str(message.get("tool_call_id") or ""), documents,
    )


def _calls(calls: Any) -> list[tuple[str, str, str]]:
    read = []
    for call in _dicts(calls):
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        arguments = function.get("arguments") or ""
        written = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
        read.append((str(call.get("id") or ""), str(function.get("name") or ""), written))
    return read


def _texts(content: Any) -> Iterator[str]:
    if isinstance(content, str):
        yield content
    for part in content if isinstance(content, list) else []:
        if isinstance(part, str):
            yield part
        elif isinstance(part, dict):
            yield part["text"] if part.get("type") == "text" and isinstance(part.get("text"), str) else _attachment(part)


def _attachment(part: dict[str, Any]) -> str:
    """The kind and the size of what is not a text. Its address or its name can say too much."""
    kind = next((kind for kind in ("image", "audio", "video") if kind in str(part.get("type"))), "file")
    value = next((part[key] for key in ("image_url", "input_audio", "video_url", "file") if key in part), None)
    if isinstance(value, dict):
        value = next((value[key] for key in ("url", "data", "file_data") if key in value), None)
    if not isinstance(value, str) or value.startswith(("http://", "https://")):
        return f"\n[{kind}: not sent]\n"
    return f"\n[{kind}, {max(1, len(value.partition(',')[2] or value) * 3 // 4096)} KB: not sent]\n"


_START, _END = re.compile(r"\[Start of the (document|search result)\]"), re.compile(r"\[End of the (?:document|search result)\]")


def _without_documents(text: str) -> tuple[str, list[str]]:
    """The text files of the app, that Nadir wrote in the question, and the text without them.

    Without the mark of the end, everything up to the next file is taken for the file.
    """
    pieces = _START.split(text)
    kept, documents = [pieces[0]], []
    for kind, content in zip(pieces[1::2], pieces[2::2], strict=True):
        last = max((end.end() for end in _END.finditer(content)), default=len(content))
        documents.append(content[:last])
        kept += [f"[{kind}, {last} characters: not sent]", content[last:]]
    return "".join(kept), documents


# --- Hiding ---

# Shorter, it is a word that any text can hold.
_SHORTEST_PROMPT, _SHORTEST_SENTENCE = 5, 15
_SENTENCES = re.compile(r"(?<=[.!?:;])\s+|\n+")


_AROUND_A_SENTENCE = " .!?:;-*#>\"'"
_AROUND_A_VALUE, _SHORTEST_BARE_VALUE = ".,:;!?*_~", 3


class _Instructions:
    """The instructions of a specialized model: a model can repeat them in its answer."""

    def __init__(self, prompt: str) -> None:
        whole = " ".join(prompt.split())
        sentences = {" ".join(piece.split()).strip(_AROUND_A_SENTENCE) for piece in _SENTENCES.split(prompt)}
        long = sorted((piece for piece in sentences if len(piece) >= _SHORTEST_SENTENCE), key=len, reverse=True)
        self._pieces = [whole, *long] if len(whole) >= _SHORTEST_PROMPT else []

    def removed(self, text: str) -> str:
        """The text without them. In JSON, they are looked for in each value."""
        if not self._pieces:
            return text
        values = [text]

        def note(value: str) -> str:
            values.append(value)
            return value

        checked_in_json(text, note)
        plain = " ".join(" ".join(values).split()).lower()
        if not any(piece.lower() in plain for piece in self._pieces):
            return text
        return self._without(checked_in_json(text, self._without))

    def _without(self, text: str) -> str:
        plain = " ".join(text.split()).lower()
        for piece in self._pieces:
            if piece.lower() in plain:
                text = re.sub(r"\s+".join(map(re.escape, piece.split())), "[instructions: not sent]", text, flags=re.IGNORECASE)
        return text


class _Cleaner:
    """Hides what must not leave. A value found once is hidden everywhere: it can be said again without its context."""

    def __init__(self, target: GatewayTarget, marks: dict[str, str]) -> None:
        known = protection_rules()
        always: Rules = {
            # All the kinds, without the exceptions of the user: they were made for the models of this Mac.
            PERSONAL: PersonalRule(question=MASK, answer=MASK),
            SECRETS: replace(known[SECRETS], question=MASK, answer=MASK),
        }
        others = {name: known[name] for name in target.rules if name not in always}
        self._always = Side(QUESTION, always, set())
        self._question, self._answer = (Side(side, {**always, **others}, set()) for side in (QUESTION, ANSWER))
        # The mark of each value, by the value in small letters.
        self._marks: dict[str, str] = {}
        self._counts: dict[str, int] = {}
        self._given_marks, self._identity = marks, target.identity
        prompt = target.special.system_prompt if target.special else ""
        self._instructions = _Instructions(prompt)
        self._find(self._always, prompt)

    def read(self, question: list[_Said], answer: list[_Said], other: str) -> tuple[list[_Said], list[_Said]]:
        """Find the private values in all the texts, even those that are too long to leave: a value of the end can be
        said again at the start. ``hidden`` then hides them in what leaves.

        Raises:
            Blocked, ProtectionError: a rule refuses a text, or failed.
        """
        question = [self._each(said, self._instructions.removed) for said in question]
        for said in question:
            for text in (*_all_texts(said), *said.unsent):
                self._find(self._question, text)
        # The marks of the model become those of the copy, so that they say the same thing on both sides.
        answer = [self._each(replace(said, text=self._named(said.text)), self._with_own_marks) for said in answer]
        for said in answer:
            for text in _all_texts(said):
                self._find(self._answer, text)
        self._find(self._always, other)
        self._marks.update({_small(mark): mark for mark in self._marks.values()})
        self._longest = max(map(len, self._marks), default=0)
        return question, answer

    def is_plain(self, text: str) -> bool:
        return bool(text) and self.hidden(text, len(text)) == text

    def _each(self, said: _Said, change: Any) -> _Said:
        """The same message, with each text changed."""
        calls = [(change(identifier), change(name), change(_plain_json(arguments))) for identifier, name, arguments in said.calls]
        return replace(said, text=change(_plain_json(said.text)), calls=calls, result_of=change(said.result_of))

    def _named(self, text: str) -> str:
        """Without the instructions, then without the name of the real model."""
        text = self._instructions.removed(text)
        return NameGuard(self._identity).feed(text, last=True) if self._identity else text

    def _with_own_marks(self, text: str) -> str:
        def own(mark: re.Match[str]) -> str:
            value = self._given_marks.get(mark[0])
            return mark[0] if value is None else self._marks.get(_small(value), "[HIDDEN]")

        return HIDDEN.sub(own, self._instructions.removed(text))

    def _find(self, side: Side, text: str) -> None:
        def each(piece: str) -> str:
            found = side.find(piece)
            alone = [item for name, item in found if side.active[name][1] == MASK]
            for item in (*side.to_mask(found), *alone):
                self._hide(piece[item.start:item.end], item.label)
            return piece

        # In JSON, the name of a value says that it is a secret, and a value can be written with other signs.
        each(text)
        checked_in_json(text, each)

    def _hide(self, value: str, label: str) -> None:
        mark = self._marks.get(_small(value))
        if mark is None:
            self._counts[label] = self._counts.get(label, 0) + 1
            mark = f"[{label}_{self._counts[label]}]"
        # The end of a sentence can be taken with a secret, which is then said again without it.
        bare = value.strip(_AROUND_A_VALUE)
        for shape in (value, bare) if len(bare) >= _SHORTEST_BARE_VALUE else (value,):
            # As it is, and as JSON writes it.
            for written in (shape, json.dumps(shape, ensure_ascii=False)[1:-1]):
                self._marks.setdefault(_small(written), mark)

    def hidden(self, text: str, room: int) -> str:
        """The start of a text, up to ``room`` characters, without the private values. One on the cut is hidden whole."""
        start = text[:room + self._longest]
        pieces, place = [], 0
        for first, end, mark in _joined(self._places(_small(start))):
            if first >= room:
                break
            pieces += [start[place:first], mark]
            place = end
        return "".join([*pieces, start[place:room]])

    def _places(self, small: str) -> Iterator[tuple[int, int, str]]:
        """Where each value is. A mark of the copy is found too, so that nothing changes inside it."""
        for value, mark in self._marks.items():
            place = small.find(value)
            while place >= 0:
                end = place + len(value)
                # A forbidden word is a whole word, for the rule too.
                if not mark.startswith(f"[{WORD}_") or not _is_in_a_word(small, place, end):
                    yield place, end, mark
                place = small.find(value, place + 1)


def _is_in_a_word(text: str, place: int, end: int) -> bool:
    around = text[max(0, place - 1):place] + text[end:end + 1]
    return any(letter.isalnum() or letter == "_" for letter in around)


def _small(text: str) -> str:
    """In small letters, with the same length: a place in one is a place in the other."""
    small = text.lower()
    return small if len(small) == len(text) else "".join(letter.lower()[:1] or letter for letter in text)


def _joined(places: Iterable[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """In order. Two values that overlap are hidden together, under the mark of the first."""
    joined: list[tuple[int, int, str]] = []
    for first, end, mark in sorted(places, key=lambda place: (place[0], -place[1])):
        if joined and first < joined[-1][1]:
            before = joined[-1]
            joined[-1] = (before[0], max(before[1], end), before[2])
        else:
            joined.append((first, end, mark))
    return joined


def _plain_json(text: str) -> str:
    """The same JSON, where a letter is never written with its number: a value could not be found."""
    if "\\" not in text or text.lstrip()[:1] not in ("{", "["):
        return text
    try:
        return json.dumps(json.loads(text), ensure_ascii=False)
    except (ValueError, RecursionError):
        return text


def _all_texts(said: _Said) -> Iterable[str]:
    return [said.text, said.result_of, *(text for call in said.calls for text in call)]


# --- Writing: the format of OpenTelemetry for the messages ---


def _limited(messages: list[_Said], cleaner: _Cleaner) -> tuple[list[dict[str, Any]], bool]:
    """The last messages, up to the limit. What is missing is said in its place."""
    room, is_cut = _Room(cleaner), False
    kept: list[dict[str, Any]] = []
    for position in range(len(messages) - 1, -1, -1):
        if room.left <= 0:
            note = f"[{position + 1} earlier messages not sent: {LONGEST_TEXT} characters at most]"
            return [{"role": "system", "parts": [{"type": "text", "content": note}]}, *kept], True
        said = messages[position]
        parts = _parts(said, room)
        kept.insert(0, {"role": said.role, "parts": parts})
        is_cut = is_cut or room.is_cut
    return kept, is_cut


class _Room:
    """The characters that can still be sent."""

    def __init__(self, cleaner: _Cleaner) -> None:
        self._cleaner, self.left, self.is_cut = cleaner, LONGEST_TEXT, False

    def take(self, text: str) -> str:
        """What can leave of a text, private values hidden."""
        room = max(0, self.left)
        hidden = self._cleaner.hidden(text, room)
        shown, size = hidden[:room], max(len(text), len(hidden))
        # An empty text takes some room too.
        self.left -= size + 1
        if size <= room:
            return shown
        self.is_cut = True
        return f"{shown}\n[Cut by Nadir: {len(text)} characters in all]"


def _parts(said: _Said, room: _Room) -> list[dict[str, Any]]:
    if said.result_of or said.role == "tool":
        return [{"type": "tool_call_response", "id": room.take(said.result_of), "response": room.take(said.text)}]
    text = [{"type": "text", "content": room.take(said.text)}] if said.text or not said.calls else []
    return [*text, *(
        {"type": "tool_call", "id": room.take(identifier), "name": room.take(name), "arguments": room.take(arguments)}
        for identifier, name, arguments in said.calls
    )]


def _written(messages: list[dict[str, Any]]) -> str:
    # An emoji that an app cut in two cannot be written.
    return json.dumps(messages, ensure_ascii=False).encode("utf-8", "replace").decode()
