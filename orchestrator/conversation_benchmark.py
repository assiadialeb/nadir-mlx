"""A conversation that grows: does the model read it again at each message? (MLX-192)"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import httpx

# Tokens of the whole conversation, after each long message.
LENGTHS: dict[str, tuple[int, ...]] = {"quick": (2000, 8000), "full": (2000, 8000, 32000)}
PRESETS = (
    {"id": "quick", "name": "Quick", "help": "Up to 8,000 tokens, a few pages. About 1 minute."},
    {"id": "full", "name": "Full", "help": "Up to 32,000 tokens, like a day with an assistant. 5 minutes or more."},
)
GROWING, TURNS, TOOLS = "growing", "turns", "tools"

_ANSWER_TOKENS = 64
_ROOM_TOKENS = 500
_TIMEOUT_SECONDS = 600
_FIRST_GUESS_TOKENS_PER_LINE = 22.0
_REUSED, _READ_AGAIN = 0.7, 0.3
_CLEAR_WAIT_MS = 1000  # Reading again must take at least this long to be seen.
_LONG_TEXT_TOKENS = 1000
_WHOLE = 0.85  # Below this part of what was sent, the server left something out.
_QUESTION = "In one short sentence: which team is named first?"
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"month": {"type": "string", "description": "Name of the month, in English."}},
                "required": ["month"],
            },
        },
    }
    for name, description in (
        ("read_deliveries", "Read the list of the deliveries of one month, with the team and the place of each."),
        ("read_absences", "Read the list of the people who were away during one month, with the reason."),
        ("read_orders", "Read the orders received during one month, with their amount and their customer."),
    )
]


@dataclass(frozen=True)
class Reply:
    """What the server said, and how long it took."""

    text: str
    prompt_tokens: int
    cached_tokens: int | None  # None: the server does not say it.
    starts_ms: float
    speed: float | None


Ask = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], Reply]


# Asking


class _Stream:
    """Collects a streamed answer."""

    def __init__(self) -> None:
        self.text = ""
        self.usage: dict[str, Any] = {}
        self.first: float | None = None

    def add(self, chunk: dict[str, Any]) -> None:
        if chunk.get("error"):
            error = chunk["error"]
            raise ValueError(str(error.get("message") if isinstance(error, dict) else error))
        self.usage = chunk.get("usage") or self.usage
        delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
        self.text += delta.get("content") or ""
        said = any(delta.get(key) for key in ("content", "reasoning", "reasoning_content", "tool_calls"))
        if said and self.first is None:
            self.first = time.perf_counter()

    def reply(self, started: float) -> Reply:
        ended = time.perf_counter()
        prompt, written = (int(self.usage.get(key) or 0) for key in ("prompt_tokens", "completion_tokens"))
        if self.first is None:
            raise ValueError("The model gave no answer.")
        if not prompt:
            raise ValueError("The server does not say how many tokens it reads.")
        writing = ended - self.first
        return Reply(
            text=self.text,
            prompt_tokens=prompt,
            cached_tokens=(self.usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            starts_ms=round((self.first - started) * 1000, 1),
            speed=round((written - 1) / writing, 1) if written > 1 and writing > 0 else None,
        )


def ask_server(client: httpx.Client, url: str, model: str) -> Ask:
    """Send messages to a chat server, with its own settings: the reasoning is not changed."""

    def ask(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> Reply:
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": _ANSWER_TOKENS,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            **({"tools": tools} if tools else {}),
        }
        answer, started = _Stream(), time.perf_counter()
        with client.stream("POST", url, json=body, timeout=_TIMEOUT_SECONDS) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data:") and line != "data: [DONE]":
                    answer.add(json.loads(line[5:]))
        return answer.reply(started)

    return ask


def _reason(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return "the key was refused (401)." if code == 401 else f"the server answered with the error {code}."
    if isinstance(exc, httpx.TimeoutException):
        return f"no answer after {_TIMEOUT_SECONDS // 60} minutes."
    if isinstance(exc, httpx.HTTPError):
        return "the connection with the server was lost."
    return str(exc)


# Talking


class _Conversation:
    """The messages sent so far, and one line of result for each request."""

    def __init__(self, ask: Ask, part: str, name: str, tools: list[dict[str, Any]] | None = None) -> None:
        self._ask, self._part, self._name, self._tools = ask, part, name, tools
        # New at each test, and at the start: what an older test left in memory cannot help.
        self._mark = uuid.uuid4().hex[:12]
        self._messages: list[dict[str, Any]] = []
        self._lines = 0
        self._tokens_per_line = _FIRST_GUESS_TOKENS_PER_LINE
        self.tokens = 0

    def text(self, tokens: int) -> str:
        """A text without repetition, of about this number of tokens."""
        count = max(1, round(tokens / self._tokens_per_line))
        first, self._lines = self._lines, self._lines + count
        lines = (
            f"Line {n}: team {n * 7 % 97} moved {n * 13 % 89} boxes to warehouse {n * 31 % 83}, then went home."
            for n in range(first, first + count)
        )
        return f"Notes {self._mark}.\n" + "\n".join(lines)

    def grow(self, target: int, label: str) -> dict[str, Any]:
        """Send a long text, that brings the conversation to this number of tokens."""
        before, tokens_per_line = self._lines, self._tokens_per_line
        content = f"{self.text(target - self.tokens)}\n\n{_QUESTION}"
        row = self.send([{"role": "user", "content": content}], label)
        lines = self._lines - before
        self._tokens_per_line = (row["prompt_tokens"] - row["known_tokens"]) / lines
        # The first text only gives the size of a line.
        expected = row["known_tokens"] + lines * tokens_per_line
        return row | {"shortened": row["known_tokens"] > 0 and row["prompt_tokens"] < _WHOLE * expected}

    def question(self, label: str) -> dict[str, Any]:
        return self.send([{"role": "user", "content": _QUESTION}], label)

    def send(self, messages: list[dict[str, Any]], label: str) -> dict[str, Any]:
        asked = [*self._messages, *messages]
        reply = self._ask(asked, self._tools)
        # A reasoning that was cut leaves no text. Apps do not send it back either.
        self._messages = [*asked, {"role": "assistant", "content": reply.text.strip() or "Understood."}]
        known, self.tokens = self.tokens, reply.prompt_tokens
        return {
            "part": self._part,
            "conversation": self._name,
            "label": label,
            "prompt_tokens": reply.prompt_tokens,
            "known_tokens": known,
            "cached_tokens": reply.cached_tokens,
            "starts_ms": reply.starts_ms,
            "speed": reply.speed,
        }

    def tool_result(self, tokens: int, label: str) -> dict[str, Any]:
        """Send the result of a tool, as if the model had asked for it."""
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_deliveries", "arguments": '{"month": "May"}'},
        }
        self._messages[-1] = {"role": "assistant", "content": "", "tool_calls": [call]}
        return self.send([{"role": "tool", "tool_call_id": "call_1", "content": self.text(tokens)}], label)


def _grow(first: _Conversation, sizes: Iterable[int]) -> Iterable[dict[str, Any]]:
    for size in sizes:
        yield first.grow(size, f"Long text, up to {size:,} tokens")
        yield first.question(f"Short question, after {size:,} tokens")


def _take_turns(first: _Conversation, ask: Ask, size: int) -> Iterable[dict[str, Any]]:
    second = _Conversation(ask, TURNS, "B")
    yield second.grow(size, "Second conversation, long text")
    yield first.question("Back to the first one") | {"part": TURNS}
    yield second.question("Back to the second one")


def _use_tools(ask: Ask, size: int) -> Iterable[dict[str, Any]]:
    chat = _Conversation(ask, TOOLS, "C", _TOOLS)
    request = f"{chat.text(1)}\n\nWhich deliveries arrived in May?"
    yield chat.send([{"role": "user", "content": request}], "Request, with three tools")
    yield chat.tool_result(size, "Long result of a tool")
    yield chat.question("Short question")


def measure_conversation(ask: Ask, length: str, limit: int | None = None) -> dict[str, Any]:
    """Run the three parts, and give one line for each message.

    Raises:
        ValueError: nothing could be measured.
    """
    sizes, warnings = list(LENGTHS[length]), []
    # Above three quarters of its limit, mlx-vlm replaces the start of the conversation by a summary.
    longest = sizes[-1] if limit is None else (limit * 3 // 4 - _ROOM_TOKENS) // 100 * 100
    if longest < sizes[-1]:
        if longest < sizes[0]:
            raise ValueError(f"This model accepts {limit:,} tokens: too few for this test.")
        sizes = sorted({min(size, longest) for size in sizes})
        warnings.append(f"This server accepts {limit:,} tokens: longer conversations were not tried.")
    first = _Conversation(ask, GROWING, "A")
    messages: list[dict[str, Any]] = []
    parts = (
        ("The long conversation stopped", _grow(first, sizes)),
        ("Two conversations in turn were not fully measured", _take_turns(first, ask, sizes[0])),
        ("The conversation with tools was not fully measured", _use_tools(ask, sizes[0])),
    )
    for problem, steps in parts:
        try:
            for row in steps:
                messages.append(row)
        except (httpx.HTTPError, ValueError) as exc:
            if not messages:
                raise ValueError(f"No request was answered: {_reason(exc)}") from exc
            warnings.append(f"{problem}: {_reason(exc)}")
    if any(row.get("shortened") or row["prompt_tokens"] < _WHOLE * row["known_tokens"] for row in messages):
        warnings.append("The server shortened the conversation by itself: its limit is too low for this test.")
    return {"length": length, "messages": messages, "warnings": warnings}


# Understanding


def _share(row: dict[str, Any]) -> float | None:
    """Part of what the model had already read that it did not read again. None for a first message."""
    known = row["known_tokens"]
    return min(1.0, row["cached_tokens"] / known) if known else None


def _share_from_time(row: dict[str, Any], tokens_per_ms: float) -> float | None:
    """The same, for a server that does not say it. None when the time proves nothing."""
    known, sent = row["known_tokens"], row["prompt_tokens"]
    is_question = known > 0.9 * sent
    if not is_question or known / tokens_per_ms < _CLEAR_WAIT_MS:
        return None
    return min(1.0, max(0.0, (sent - row["starts_ms"] * tokens_per_ms) / known))


def _reading_speed(messages: list[dict[str, Any]]) -> float | None:
    """The best speed seen on a long text: the first message is slowed down by the start of the model."""
    texts = [(row["prompt_tokens"] - row["known_tokens"], row["starts_ms"]) for row in messages]
    return max((new / wait for new, wait in texts if new >= _LONG_TEXT_TOKENS and wait > 0), default=None)


def part_verdicts(conversation: dict[str, Any]) -> dict[str, str]:
    """For each part that was measured: ``reused``, ``again`` or ``partly``."""
    messages = conversation.get("messages") or []
    says_it = any(row["cached_tokens"] is not None for row in messages)
    speed = None if says_it else _reading_speed(messages)
    shares: dict[str, list[float]] = {}
    for row in messages:
        if says_it:
            # Some servers say nothing instead of zero.
            share = _share(row | {"cached_tokens": row["cached_tokens"] or 0})
        else:
            share = _share_from_time(row, speed) if speed else None
        if share is not None:
            shares.setdefault(row["part"], []).append(share)
    return {part: _verdict(values) for part, values in shares.items()}


def _verdict(shares: list[float]) -> str:
    if min(shares) >= _REUSED:
        return "reused"
    return "again" if max(shares) <= _READ_AGAIN else "partly"
