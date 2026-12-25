"""Limit concurrent upstream MLX requests per instance and across the gateway.

A single coordinator reserves **global** and **per-instance** capacity together,
so a request waiting on a full instance never holds a global slot. Interactive
waiters are preferred; batch traffic is capped by ``NADIR_GATEWAY_BATCH_MAX_SHARE``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator

from django.conf import settings

from orchestrator.env_utils import env_float, env_int, env_str
from orchestrator.gateway.gpu_scheduler import (
    Choose,
    GatewayUpstreamScheduler,
    RequestPriority,
    Seat,
    current_request_priority,
    first_seat,
)
from orchestrator.gateway.router import GatewayTarget

MSG_QUEUE_TIMEOUT = (
    "Timed out waiting for an upstream inference slot. "
    "Increase NADIR_GATEWAY_MAX_CONCURRENT_UPSTREAM, "
    "NADIR_GATEWAY_MAX_CONCURRENT_GLOBAL or the instance override."
)


@dataclass
class _CoordinatorHolder:
    """The process-wide coordinator, once created."""

    current: GatewayUpstreamScheduler | None = None


_shared = _CoordinatorHolder()
# Requests by server, those that wait for their turn included.
_in_progress: Counter[int] = Counter()


def requests_in_progress(instance_id: int) -> bool:
    return _in_progress[instance_id] > 0


def all_requests_in_progress() -> int:
    """For the engines of this Mac."""
    return _in_progress.total()


def _read_positive_int(raw_value: object) -> int | None:
    if raw_value is None or raw_value == "":
        return None
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _limit_from_env(name: str) -> int | None:
    raw = env_str(name, "")
    if not raw:
        return _read_positive_int(getattr(settings, name))
    return _read_positive_int(raw)


def default_max_concurrent_upstream() -> int | None:
    """Per-instance default from NADIR_GATEWAY_MAX_CONCURRENT_UPSTREAM (0 = unlimited)."""
    return _limit_from_env("NADIR_GATEWAY_MAX_CONCURRENT_UPSTREAM")


def global_max_concurrent_upstream() -> int | None:
    """Cross-instance cap from NADIR_GATEWAY_MAX_CONCURRENT_GLOBAL (0 = unlimited)."""
    return _limit_from_env("NADIR_GATEWAY_MAX_CONCURRENT_GLOBAL")


def batch_line_parallelism() -> int:
    """Parallel upstream calls a batch worker should use (matches scheduler batch pool)."""
    global_limit = global_max_concurrent_upstream()
    if global_limit is None:
        return max(1, env_int("NADIR_BATCH_LINE_CONCURRENCY", 4))
    share = batch_max_share()
    if share <= 0.0:
        return 1
    if share >= 1.0:
        return global_limit
    return max(1, int(global_limit * share))


def batch_max_share() -> float:
    """Fraction of the global pool batch traffic may hold (0–1)."""
    raw = env_str("NADIR_GATEWAY_BATCH_MAX_SHARE", "")
    if not raw:
        value = getattr(settings, "NADIR_GATEWAY_BATCH_MAX_SHARE", 0.5)
    else:
        try:
            value = float(raw)
        except ValueError:
            value = 0.5
    return min(1.0, max(0.0, float(value)))


def queue_timeout_seconds() -> float:
    raw = env_str("NADIR_GATEWAY_QUEUE_TIMEOUT_SECONDS", "")
    if not raw:
        return env_float(
            "NADIR_GATEWAY_PROXY_TIMEOUT_SECONDS",
            float(settings.NADIR_GATEWAY_PROXY_TIMEOUT_SECONDS),
        )
    return float(raw)


def _configured_instance_limit(target: GatewayTarget) -> int | None:
    if target.max_concurrent_upstream is None:
        return default_max_concurrent_upstream()
    if target.max_concurrent_upstream == 0:
        return None
    return target.max_concurrent_upstream


def resolve_max_concurrent_upstream(target: GatewayTarget) -> int | None:
    """Return the per-instance cap, or None when unlimited.

    Never exceeds the instance ``decode_concurrency``: requests above it would
    queue inside mlx-lm, outside the gateway priority ordering.
    """
    limit = _configured_instance_limit(target)
    if target.decode_concurrency is None:
        return limit
    if limit is None:
        return target.decode_concurrency
    return min(limit, target.decode_concurrency)


def _get_coordinator() -> GatewayUpstreamScheduler:
    global_limit = global_max_concurrent_upstream()
    share = batch_max_share()
    current = _shared.current
    if (
        current is None
        or current.global_limit != global_limit
        or current.batch_max_share != share
    ):
        current = GatewayUpstreamScheduler(global_limit, batch_max_share=share)
        _shared.current = current
    return current


def reset_upstream_coordinator_for_tests() -> None:
    """Drop the process-wide coordinator (tests only)."""
    _shared.current = None


@asynccontextmanager
async def upstream_concurrency_slot(target: GatewayTarget) -> AsyncIterator[None]:
    """Acquire global + instance slots atomically; wait in queue until timeout."""
    if target.helper:
        yield  # The place is chosen when the request leaves, among several Macs (MLX-227).
        return
    async with free_seat([seat_of(target)]):
        yield


def engine_load(instance_id: int) -> int:
    """The requests that this engine works on now."""
    return _get_coordinator().instance_in_use.get(instance_id, 0)


def seat_of(target: GatewayTarget) -> Seat:
    return Seat(target.instance_id, resolve_max_concurrent_upstream(target), is_here=not target.helper)


@asynccontextmanager
async def free_seat(seats: Sequence[Seat], choose: Choose = first_seat) -> AsyncIterator[Seat]:
    """Wait for a place on one of these engines, in the queue of all the requests."""
    coordinator, priority = _get_coordinator(), current_request_priority()
    # A model of this Mac does not stop while a request can still come to it.
    here = [seat.instance_id for seat in seats if seat.is_here]
    _in_progress.update(here)
    try:
        seat = await _wait_for_a_seat(coordinator, seats, choose, priority)
        if not seat.is_here:
            _in_progress.subtract(here)
            here = []
        try:
            yield seat
        finally:
            coordinator.release(seat, priority=priority)
    finally:
        _in_progress.subtract(here)


async def _wait_for_a_seat(
    coordinator: GatewayUpstreamScheduler, seats: Sequence[Seat], choose: Choose, priority: RequestPriority,
) -> Seat:
    from orchestrator.gateway.request_timing import get_active_collector

    collector = get_active_collector()
    if collector is not None:
        collector.mark_queue_enter()
    try:
        seat = await coordinator.acquire(
            seats, priority=priority, timeout_seconds=max(0.0, queue_timeout_seconds()), choose=choose,
        )
    except TimeoutError as exc:
        if collector is not None:
            collector.set_error("upstream_queue_timeout")
        raise UpstreamQueueTimeoutError(MSG_QUEUE_TIMEOUT) from exc
    if collector is not None:
        collector.mark_queue_acquired()
    return seat


class UpstreamQueueTimeoutError(Exception):
    """Raised when a request waits too long for an upstream inference slot."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message
