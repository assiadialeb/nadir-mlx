"""The register of what each person uses: numbers only, never what is written (MLX-206).

The gateway gives a line for each request that reached a model. The lines wait in memory and are written
together by a thread, so an answer never waits for the database.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from django.conf import settings
from django.db import DatabaseError, DataError, IntegrityError, close_old_connections, transaction
from django.db.models import Sum
from django.utils import timezone

from orchestrator.env_utils import env_int
from orchestrator.models import UsageLine

logger = logging.getLogger(__name__)

WRITE_EVERY_SECONDS = 1.0
_LINES_AT_ONCE = 5000
_TIDY_EVERY = timedelta(days=1)

# What a line counts. The totals add them up.
AMOUNTS = ("requests", "tokens_read", "tokens_cached", "tokens_written", "images", "characters", "milliseconds")
_KEPT_IN_TOTALS = ("person", "key", "group", "mac", "model", "is_estimate", "price")


@dataclass
class _Register:
    """The lines that wait. One for each process: only the gateway has some."""

    waiting: deque[UsageLine] = field(default_factory=deque)
    lock: threading.Lock = field(default_factory=threading.Lock)
    # Held while lines are written: they are never written by two threads at once.
    writing: threading.Lock = field(default_factory=threading.Lock)
    stop: threading.Event = field(default_factory=threading.Event)
    writer: threading.Thread | None = None
    tidied_at: datetime | None = None


_register = _Register()


def record(line: UsageLine) -> None:
    """Keep a line for the next writing. It never waits."""
    with _register.lock:
        _register.waiting.append(line)
        if _register.writer is None:
            _start_writer()


def _start_writer() -> None:
    _register.stop.clear()
    _register.writer = threading.Thread(target=_write_forever, name="nadir-usage", daemon=True)
    _register.writer.start()


def _write_forever() -> None:
    while not _register.stop.wait(WRITE_EVERY_SECONDS):
        try:
            write_waiting_lines()
            _tidy_once_a_day()
        except Exception:
            logger.exception("Usage: the writer failed. It tries again.")
        finally:
            close_old_connections()


def close_register() -> None:
    """When the gateway stops: write what waits."""
    with _register.lock:
        writer, _register.writer = _register.writer, None
    if writer is None:
        return
    _register.stop.set()
    writer.join(timeout=5)
    write_waiting_lines()


def write_waiting_lines() -> None:
    """Write the lines that wait. Those that cannot be written stay for the next time."""
    with _register.writing:
        while lines := _next_lines():
            refused = _write(lines)
            if refused:
                with _register.lock:
                    _register.waiting.extendleft(reversed(refused))
                    count = len(_register.waiting)
                _tell_the_administrator(count, since=refused[0].at)
                return
        _tell_the_administrator(0)


def write_now() -> None:
    """Before reading the register: its lines are up to date. A process without a line leaves the others alone."""
    # The thread may be writing some at this moment.
    with _register.writing:
        has_some = bool(_register.waiting)
    if has_some:
        write_waiting_lines()


def _next_lines() -> list[UsageLine]:
    with _register.lock:
        return [_register.waiting.popleft() for _ in range(min(_LINES_AT_ONCE, len(_register.waiting)))]


def _write(lines: list[UsageLine]) -> list[UsageLine]:
    """Write these lines, and return those that the database refused."""
    try:
        _insert(lines)
        return []
    except (DataError, IntegrityError, ValueError, OverflowError):
        # One of them is wrong: the others must not wait for it.
        return [line for line in lines if not _write_alone(line)]
    except DatabaseError as error:
        logger.error("Usage: %d lines wait, the database refused them: %s", len(lines), type(error).__name__)
        return lines


def _write_alone(line: UsageLine) -> bool:
    try:
        _insert([line])
        return True
    except (DatabaseError, ValueError, OverflowError) as error:
        logger.error("Usage: the database refused a line: %s", type(error).__name__)
        return False


def _insert(lines: list[UsageLine]) -> None:
    # A line has a number of its own: when a writing is tried again, it is not counted twice.
    with transaction.atomic():
        UsageLine.objects.bulk_create(lines, ignore_conflicts=True, batch_size=500)


# A page cannot see the memory of the gateway: the lines that cannot be written are told in a file.


@dataclass(frozen=True)
class Waiting:
    count: int
    since: datetime


def _waiting_file() -> Path:
    return Path(settings.NADIR_RUNTIME_STATE_DIR) / "usage-waiting.json"


def _tell_the_administrator(count: int, since: datetime | None = None) -> None:
    path = _waiting_file()
    if not count or since is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"count": count, "since": since.isoformat()}), encoding="utf-8")


def lines_that_cannot_be_written() -> Waiting | None:
    try:
        told = json.loads(_waiting_file().read_text(encoding="utf-8"))
        return Waiting(int(told["count"]), datetime.fromisoformat(told["since"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


# After some months, the lines of a day become totals.


def months_of_detail() -> int:
    return max(1, env_int("NADIR_USAGE_DETAIL_MONTHS", 13))


def start_of_month(moment: datetime, months_before: int = 0) -> datetime:
    """The first moment of the month, on the clock of this Mac."""
    month = timezone.localtime(moment).replace(day=1, hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    index = month.year * 12 + month.month - 1 - months_before
    return timezone.make_aware(month.replace(year=index // 12, month=index % 12 + 1))


def _tidy_once_a_day() -> None:
    now = timezone.now()
    if _register.tidied_at is None or now - _register.tidied_at >= _TIDY_EVERY:
        # Before the work: a failure waits for tomorrow, and does not fill the log.
        _register.tidied_at = now
        make_totals_of_old_lines(now)


def make_totals_of_old_lines(now: datetime) -> int:
    """Replace the lines of each old day by its totals. Returns how many days were done."""
    limit = start_of_month(now, months_of_detail())
    days = 0
    while (oldest := UsageLine.objects.filter(is_total=False, at__lt=limit).order_by("at").first()) is not None:
        day = timezone.localtime(oldest.at).replace(hour=0, minute=0, second=0, microsecond=0)
        _make_totals(day)
        days += 1
    return days


def _make_totals(day: datetime) -> None:
    # Not + 24 hours: two days of the year have 23 or 25.
    next_day = timezone.make_aware(day.replace(tzinfo=None) + timedelta(days=1))
    with transaction.atomic():
        lines = UsageLine.objects.filter(is_total=False, at__gte=day, at__lt=next_day)
        sums: Any = lines.order_by().values(*_KEPT_IN_TOTALS).annotate(**{f"all_{name}": Sum(name) for name in AMOUNTS})
        totals = [
            UsageLine(
                at=day, is_total=True, **{name: row[name] for name in _KEPT_IN_TOTALS},
                **{name: row[f"all_{name}"] for name in AMOUNTS},
            )
            for row in sums
        ]
        lines.delete()
        UsageLine.objects.bulk_create(totals)
