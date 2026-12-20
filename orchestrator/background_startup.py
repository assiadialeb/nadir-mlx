"""Defer background ORM work until Django finishes ``AppConfig.ready()``."""

from __future__ import annotations

import time

BACKGROUND_START_DELAY_SECONDS = 1.0


def wait_until_apps_ready(
    delay: float = BACKGROUND_START_DELAY_SECONDS,
) -> None:
    """Sleep so daemon threads do not query the DB during app initialization."""
    if delay > 0:
        time.sleep(delay)