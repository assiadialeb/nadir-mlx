"""Keep the logs of the models and of the Mac app under a maximum size (MLX-167).

The program that writes a log keeps it open, so the file is shortened in place: a new
file would stay empty while the old one, invisible, keeps growing. The writer must open
its log in append mode, or its next line would leave a hole where the old text was.
"""

from __future__ import annotations

import logging
import os
import stat
import time
from collections.abc import Iterator
from pathlib import Path

from django.conf import settings

logger = logging.getLogger(__name__)

MAX_LOG_BYTES = 10 * 1024 * 1024
KEPT_LOG_BYTES = MAX_LOG_BYTES // 2
CHECK_INTERVAL_SECONDS = 30.0
# Set by the Mac app, which sends the output of ``manage.py serve`` to this file.
APP_LOG_ENV = "NADIR_APP_LOG"

_CHUNK_BYTES = 1024 * 1024
_LONGEST_LINE_BYTES = 64 * 1024


def shorten_log(path: Path) -> bool:
    """Keep only the most recent lines of a log that is too large.

    Returns:
        True when the log was shortened.
    """
    descriptor = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode) or status.st_size <= MAX_LOG_BYTES:
            return False
        recent = os.pread(descriptor, KEPT_LOG_BYTES, status.st_size - KEPT_LOG_BYTES)
        read_to = status.st_size - KEPT_LOG_BYTES + len(recent)
        # Start on a whole line, unless the first one is very long (progress bars).
        # Zeros are the hole left by a writer not in append mode.
        recent = recent[recent.find(b"\n", 0, _LONGEST_LINE_BYTES) + 1 :].replace(b"\0", b"")
        written_to = _write_all(descriptor, recent, 0)
        # Lines written in the meantime.
        while more := os.pread(descriptor, _CHUNK_BYTES, read_to):
            read_to += len(more)
            written_to = _write_all(descriptor, more, written_to)
        os.ftruncate(descriptor, written_to)
        return True
    finally:
        os.close(descriptor)


def _write_all(descriptor: int, data: bytes, offset: int) -> int:
    """Write ``data`` at ``offset`` and return where it ends."""
    while data:
        count = os.pwrite(descriptor, data, offset)
        data = data[count:]
        offset += count
    return offset


def _log_files() -> Iterator[Path]:
    yield from Path(settings.LOGS_DIR).glob("*.log")
    app_log = os.environ.get(APP_LOG_ENV)
    if app_log:
        yield Path(app_log)


def shorten_logs() -> None:
    """Check every log. One that cannot be shortened never stops Nadir or a model."""
    for path in _log_files():
        try:
            shorten_log(path)
        except OSError as error:
            logger.warning("The log %s could not be shortened: %s", path.name, error)


class LogLimiter:
    """Checks the logs from a loop that turns more often than needed."""

    def __init__(self) -> None:
        self._next_check = 0.0

    def __call__(self) -> None:
        now = time.monotonic()
        if now >= self._next_check:
            self._next_check = now + CHECK_INTERVAL_SECONDS
            shorten_logs()
