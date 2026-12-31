"""Keep the GPU ready between two requests.

A few seconds after its last job, macOS takes the model out of the memory of the GPU. To put 100 GB back takes 1.6 s,
at the start of the next answer. A tiny job from time to time prevents it, for a few minutes after each request.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

EVERY_SECONDS = 0.5
FOR_SECONDS = 300.0


def install_in_mlx_vlm() -> None:
    generation = importlib.import_module("mlx_vlm.server.generation")
    _install(generation, "_collect_pending_requests", "active", lambda active, found: active or bool(found[0]))


def install_in_mlx_lm(server: Any) -> None:
    # This server gives no time to wait while it writes an answer.
    _install(server, "_next_request", "timeout", lambda timeout, found: timeout is None or found is not None)


def _install(server: Any, name: str, option: str, is_busy: Callable[[Any, Any], bool]) -> None:
    """The thread of the GPU asks for new requests in a loop: ten times per second when there is nothing to do."""
    worker = getattr(server, "ResponseGenerator", None)
    ask = getattr(worker, name, None)
    if ask is None or option not in inspect.signature(ask).parameters:
        logger.warning("The first word is slow after a pause: this server works in another way.")
        return

    @functools.wraps(ask)
    def _ask(self: Any, *given: Any, **options: Any) -> Any:
        found = ask(self, *given, **options)
        now = time.monotonic()
        if is_busy(options.get(option, given[0] if given else None), found):
            self._last_work = self._last_touch = now
        elif _is_needed(self, now):
            self._last_touch = now
            touch()
        return found

    setattr(worker, name, _ask)


def _is_needed(generator: Any, now: float) -> bool:
    """Never before the first request."""
    worked = getattr(generator, "_last_work", None)
    return worked is not None and now - worked < FOR_SECONDS and now - generator._last_touch >= EVERY_SECONDS


def touch() -> None:
    mx = importlib.import_module("mlx.core")
    mx.eval(mx.zeros((1,)) + 1)
