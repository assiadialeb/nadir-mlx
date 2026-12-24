"""Send the measures to the monitoring tool, after the answers and beside them (MLX-201).

A request only puts its measures in a list, in memory. One thread sends them. When the tool is slow or down, the
list keeps the last 1,000 and forgets the oldest ones.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import httpx

from orchestrator import monitoring, otlp, secret_store
from orchestrator.monitoring import Connection, Status
from orchestrator.otlp import Span

logger = logging.getLogger(__name__)

MOST_WAITING = 1000
_MOST_TOGETHER = 100
_TIMEOUT_SECONDS = 10.0
# Requests that end together leave together.
_GATHER_SECONDS = 1.0
_LONGEST_PAUSE_SECONDS = 30.0

ADDRESS, KEY, NO_ANSWER, BUSY, REFUSED = "address", "key", "no answer", "busy", "refused"
PROBLEMS = {
    ADDRESS: "Wrong address: something answers there, but it is not the place where this tool receives measures.",
    KEY: "Wrong key: the tool answers, but it refuses the key.",
    NO_ANSWER: "No answer: check the address, and that the tool is running.",
    BUSY: "The tool answers, but it cannot take the measures now.",
    REFUSED: "The tool answers, but it refuses the measures that Nadir sends.",
}


def send(connection: Connection, keys: str, spans: Sequence[Span]) -> str:
    """Send to the tool. Gives the problem, one of ``PROBLEMS``, or nothing when it took them."""
    try:
        answer = httpx.post(
            connection.url, content=otlp.export_request(spans, connection.resource), timeout=_TIMEOUT_SECONDS,
            headers={"Content-Type": otlp.CONTENT_TYPE, **connection.headers(keys)},
        )
    except (httpx.HTTPError, httpx.InvalidURL):
        return NO_ANSWER
    return _problem_of(answer)


def _problem_of(answer: httpx.Response) -> str:
    if answer.status_code in (401, 403):
        return KEY
    # A page for people, or the address of another page.
    if "html" in answer.headers.get("content-type", "") or answer.status_code in (404, 405, 415) or answer.is_redirect:
        return ADDRESS
    if answer.is_success:
        return ""
    return BUSY if answer.status_code >= 500 or answer.status_code in (408, 429) else REFUSED


def test_connection(connection: Connection, keys: str) -> str:
    """Send an empty message: the tool checks the address and the key, and receives no measure."""
    return send(connection, keys, [])


@dataclass(frozen=True)
class _Item:
    """The measures of one request. ``span`` is called by the thread, never during the request."""

    span: Callable[[], Span]
    url: str


class Sender:
    """The list of what waits, and the thread that sends it."""

    def __init__(self) -> None:
        self._waiting: deque[_Item] = deque()
        self._changed = threading.Condition()
        self._thread: threading.Thread | None = None
        self._status = Status()

    def add(self, connection: Connection, span: Callable[[], Span]) -> None:
        """Keep the measures of a request. It returns at once."""
        with self._changed:
            self._keep([*self._waiting, _Item(span, connection.url)])
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="nadir-monitoring", daemon=True)
                self._thread.start()
            self._changed.notify()

    def _keep(self, items: list[_Item]) -> None:
        """Hold the lock before."""
        lost = max(0, len(items) - MOST_WAITING)
        self._waiting = deque(items[lost:])
        self._status = replace(self._status, waiting=len(self._waiting), lost=self._status.lost + lost)

    def _run(self) -> None:
        failures = 0
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._waiting)
            time.sleep(_GATHER_SECONDS if not failures else min(_LONGEST_PAUSE_SECONDS, 2.0 ** failures))
            try:
                failures = 0 if self.send_waiting() else failures + 1
            except Exception as error:  # The next ones must still leave. Its text could hold those of a request.
                logger.error("The measures cannot be sent to the monitoring tool (%s).", type(error).__name__)
                failures += 1

    def send_waiting(self) -> bool:
        """Send the oldest ones. False when they must be sent again later."""
        connection = monitoring.active_connection()
        with self._changed:
            # What was measured for another tool, or before the user turned this off, does not leave.
            kept = [item for item in self._waiting if connection is not None and item.url == connection.url]
            batch, rest = kept[:_MOST_TOGETHER], kept[_MOST_TOGETHER:]
            self._keep(rest)
        problem = ""
        if batch:
            problem = send(connection, secret_store.secret_value(monitoring.KEYS_NAME), [item.span() for item in batch])
        with self._changed:
            if problem == REFUSED:
                # The same ones would be refused again, and the next ones would wait behind them.
                self._status = replace(self._status, lost=self._status.lost + len(batch))
            elif problem:
                self._keep([*batch, *self._waiting])
            elif batch:
                self._status = replace(self._status, sent=self._status.sent + len(batch), last=time.time())
            self._status = replace(self._status, problem=problem)
            status = self._status
        monitoring.write_status(status)
        return not problem


_sender = Sender()


def add(connection: Connection, span: Callable[[], Span]) -> None:
    _sender.add(connection, span)
