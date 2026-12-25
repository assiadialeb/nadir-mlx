"""Which Mac answers first (MLX-227).

Only free places come here. A conversation goes back to the Mac that knows its beginning. Any other request goes where the
wait is the shortest, from the requests in progress and what was measured with as many.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from orchestrator.gateway.gpu_scheduler import Seat

_MOST_TALKS = 4096
# Below this size, reading the beginning again costs less than waiting.
_LONG_TALK = 4000
_NEWEST = 0.2
# An engine that was never seen so busy: how much longer an answer takes when the requests double.
_SLOWER = 1.3
# A Mac that was slow is not chosen, so nothing would correct its measure: it counts for half after this time (MLX-241).
_HALF_SECONDS = 120.0


@dataclass(frozen=True)
class Asked:
    """What the choice knows of a request. No text is kept."""

    talk: bytes = b""
    is_streamed: bool = False


@dataclass
class Choice:
    _talks: OrderedDict[bytes, int] = field(default_factory=OrderedDict)
    # Seconds for one byte of answer, by engine and by load: an engine can do several requests almost as fast as one.
    # A streamed answer has more bytes for the same words, so it is measured apart.
    _times: dict[tuple[int, bool], dict[int, float]] = field(default_factory=dict)
    _measured_at: dict[int, float] = field(default_factory=dict)
    # The engines that have answered once: the answers that began before are slow, and not measured.
    warm: set[int] = field(default_factory=set)

    def best(self, free: Sequence[Seat], busy: Mapping[int, int], asked: Asked) -> Seat:
        known = self._talks.get(asked.talk)
        seat = next((seat for seat in free if seat.instance_id == known), None)
        if seat:
            return seat
        times = {seat: self._time(seat, busy, asked) for seat in free}
        shortest = min(filter(None, times.values()), default=1.0)

        def wait(seat: Seat) -> tuple[float, int]:
            at_once = busy.get(seat.instance_id, 0)
            # A new Mac is tried soon, with one request.
            return times[seat] or shortest * (1 if at_once else 0.5), at_once

        return min(free, key=wait)

    def _time(self, seat: Seat, busy: Mapping[int, int], asked: Asked) -> float | None:
        """Measured with as many requests, or guessed from the closest load."""
        measured = self._times.get((seat.instance_id, asked.is_streamed))
        if not measured:
            return None
        load = _load(busy.get(seat.instance_id, 0) + 1)
        closest = max((known for known in measured if known <= load), default=min(measured))
        age = time.monotonic() - self._measured_at[seat.instance_id]
        return measured[closest] * _SLOWER ** max(0, load - closest) * 0.5 ** (age / _HALF_SECONDS)

    def remember(self, asked: Asked, engine: int) -> None:
        if not asked.talk:
            return
        self._talks[asked.talk] = engine
        self._talks.move_to_end(asked.talk)
        if len(self._talks) > _MOST_TALKS:
            self._talks.popitem(last=False)

    def measure(self, asked: Asked, engine: int, seconds: float, size: int, at_once: int) -> None:
        self._measured_at[engine] = time.monotonic()
        times, load, new = self._times.setdefault((engine, asked.is_streamed), {}), _load(at_once), seconds / max(1, size)
        times[load] = new + (1 - _NEWEST) * (times.get(load, new) - new)


def _load(at_once: int) -> int:
    """1, 2 to 3, 4 to 7, 8 to 15… requests are measured together."""
    return at_once.bit_length()


def asked_by(content: bytes, person_id: int | None) -> Asked:
    """``content``: the JSON for the engine."""
    try:
        body = json.loads(content)
    except ValueError:
        return Asked()
    is_streamed = bool(body.get("stream"))
    if len(content) < _LONG_TALK:
        return Asked(is_streamed=is_streamed)
    beginning = _beginning(body.get("messages"))
    if not beginning:
        return Asked(is_streamed=is_streamed)
    whole = json.dumps([person_id, body.get("model"), beginning]).encode()
    return Asked(hashlib.sha256(whole).digest(), is_streamed)


def _beginning(messages: Any) -> list[Any]:
    """Up to the first question: it is the same during the whole conversation."""
    if not isinstance(messages, list):
        return []
    roles = [message.get("role") if isinstance(message, dict) else "" for message in messages]
    return messages[:roles.index("user") + 1] if "user" in roles else []
