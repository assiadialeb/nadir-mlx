"""Send the measures to the monitoring tools, after the answers and beside them (MLX-201).

A request only puts its measures in a list, in memory. Each tool has its list and its thread: one that is slow or
down never delays the others (MLX-218). Its list then keeps the last 1,000 and forgets the oldest ones.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace

import httpx

from orchestrator import monitoring, otlp, secret_store
from orchestrator.monitoring import FIRST, Connection, Status
from orchestrator.monitoring_names import Agreement
from orchestrator.monitoring_usage import allowed
from orchestrator.otlp import Span

logger = logging.getLogger(__name__)

MOST_WAITING = 1000
_MOST_TOGETHER = 100
# In characters: a tool refuses a message that is too big.
_LARGEST_MESSAGE = 1_000_000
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
    # The choice of now: it can have changed while they waited.
    spans = [replace(span, usage=allowed(span.usage, connection.who)) for span in spans]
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


class _Item:
    """The measures of one request. ``span`` is called once by the thread, never during the request."""

    def __init__(self, make: Callable[[], Span], url: str, agreement: Agreement | None) -> None:
        self._agreement = agreement
        self._make: Callable[[], Span] | None = make
        self._span: Span | None = None
        self.url = url

    @property
    def span(self) -> Span:
        """What leaves. What was needed to make it, the original texts included, is then forgotten."""
        if self._span is None:
            make, self._make = self._make, None
            if make is None:
                raise RuntimeError("These measures could not be made.")
            self._span = make()
        if self._span.texts and not self._may_send_texts():
            # The user changed their mind while this waited: the texts are forgotten, the measures still leave.
            self._span = replace(self._span, texts={})
        return self._span

    def _may_send_texts(self) -> bool:
        return self._agreement is not None and self._agreement.url == self.url and self._agreement.is_given()

    @property
    def size(self) -> int:
        return sum(len(value) for value in self.span.texts.values() if isinstance(value, str))


class Sender:
    """The list of what waits for one tool, and the thread that sends it."""

    def __init__(self, tool_id: str = FIRST) -> None:
        self._tool_id = tool_id
        self._waiting: deque[_Item] = deque()
        self._changed = threading.Condition()
        self._thread: threading.Thread | None = None
        self._status = Status()

    def add(self, connection: Connection, span: Callable[[], Span], agreement: Agreement | None = None) -> None:
        """Keep the measures of a request. It returns at once."""
        with self._changed:
            self._keep([*self._waiting, _Item(span, connection.url, agreement)])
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
        failures, next_time = 0, 0.0
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._waiting)
            time.sleep(_GATHER_SECONDS)
            try:
                # At once, even when the tool is down: the original texts do not wait in memory.
                self.prepare()
                if time.monotonic() < next_time:
                    continue
                failures = 0 if self.send_waiting() else failures + 1
            except Exception as error:  # The next ones must still leave. Its text could hold those of a request.
                logger.error("The measures cannot be sent to the monitoring tool (%s).", type(error).__name__)
                failures += 1
            next_time = time.monotonic() + (min(_LONGEST_PAUSE_SECONDS, 2.0 ** failures) if failures else 0)

    def prepare(self) -> None:
        """Make what leaves for each item, and forget those that cannot be made."""
        with self._changed:
            items = list(self._waiting)
        broken = {id(item) for item in items if not _is_made(item)}
        if broken:
            with self._changed:
                self._keep([item for item in self._waiting if id(item) not in broken])
                self._status = replace(self._status, lost=self._status.lost + len(broken))

    def send_waiting(self) -> bool:
        """Send the oldest ones. False when they must be sent again later."""
        self.prepare()
        connection = monitoring.active_connection(self._tool_id)
        with self._changed:
            # What was measured for another tool, or before the user turned this off, does not leave.
            kept = [item for item in self._waiting if connection is not None and item.url == connection.url]
            count = _count_together(kept)
            batch, rest = kept[:count], kept[count:]
            self._keep(rest)
        problem = ""
        if batch:
            problem = send(connection, secret_store.secret_value(connection.keys_name), [item.span for item in batch])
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
        monitoring.write_status(status, self._tool_id)
        return not problem


def _is_made(item: _Item) -> bool:
    try:
        return item.span is not None
    except Exception as error:  # Its text could hold that of a request.
        logger.error("The measures of a request cannot be made (%s).", type(error).__name__)
        return False


def _count_together(items: Sequence[_Item]) -> int:
    """How many can leave in one message. Always one at least."""
    size = 0
    for count, item in enumerate(items[:_MOST_TOGETHER]):
        size += item.size
        if count and size > _LARGEST_MESSAGE:
            return count
    return min(len(items), _MOST_TOGETHER)


class _Once:
    """The measures of a request, made once for all the tools: the same ones, with the same texts hidden."""

    def __init__(self, make: Callable[[], Span]) -> None:
        self._make: Callable[[], Span] | None = make
        self._span: Span | None = None
        self._lock = threading.Lock()

    def __call__(self) -> Span:
        with self._lock:
            make, self._make = self._make, None
            if make is not None:
                self._span = make()
            if self._span is None:
                raise RuntimeError("These measures could not be made.")
            return self._span


_senders: dict[str, Sender] = {}


def add(connections: Iterable[Connection], span: Callable[[], Span], agreements: Iterable[Agreement]) -> None:
    """Keep the measures of a request for each tool. Only those with an agreement receive the texts."""
    once, given = _Once(span), {agreement.tool_id: agreement for agreement in agreements}
    for connection in connections:
        _senders.setdefault(connection.id, Sender(connection.id)).add(connection, once, given.get(connection.id))
