"""LRU eviction of on_demand instances under memory pressure (MLX-112)."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any

from orchestrator.disk_tables import Tables
from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.gateway_aliases import instance_gateway_alias
from orchestrator.gpu_memory import gpu_room_bytes, instance_start_warning
from orchestrator.lifecycle_selectors import is_on_demand_lifecycle, is_pinned_lifecycle
from orchestrator.lifecycle_services import instance_activity_at, is_wake_in_progress
from orchestrator.memory_choice import (
    AUTOMATIC,
    ECONOMY,
    PERFORMANCE,
    as_it_runs,
    as_it_starts,
    bytes_on_disk,
    memory_choice,
    model_tables,
    with_memory_choice,
)
from orchestrator.memory_pressure import (
    estimate_instance_footprint_bytes,
    host_available_bytes,
    lru_eviction_enabled,
    memory_reserve_bytes,
    part_here,
)
from orchestrator.model_utils import get_model_folder_size_bytes
from orchestrator.models import InferenceInstance

logger = logging.getLogger(__name__)

_MAX_EVICTIONS_PER_LOAD = 3
_DEFAULT_EVICTION_GRACE_SECONDS = 60
_SECONDS_TO_FREE_MEMORY = 5
_eviction_lock = threading.Lock()
_reserved_victim_ids: set[int] = set()


def eviction_grace_seconds() -> int:
    """Minimum idle age before an on_demand instance may be LRU-evicted.

    Defaults to a short grace window. Gateway traffic refreshes ``last_used_at``
    at request start/end and on a mid-request heartbeat (~15s) during long
    JSON calls and SSE streams (including prefill waits), so active generations
    stay non-evictable without a multi-minute lockout after every call. Idle
    offload uses the same timestamp.

    The effective grace is always at least ``2 ×`` the activity heartbeat so a
    misconfigured shorter grace cannot silently defeat mid-request protection.
    """
    import math

    from orchestrator.gateway.services.http_proxy import activity_heartbeat_seconds

    configured = _DEFAULT_EVICTION_GRACE_SECONDS
    raw = os.environ.get("NADIR_LRU_EVICTION_GRACE_SECONDS")
    if raw is not None and str(raw).strip():
        try:
            configured = max(0, int(raw))
        except ValueError:
            pass
    min_grace = max(0, math.ceil(2 * activity_heartbeat_seconds()))
    return max(configured, min_grace)


def list_lru_evictable_instances(*, exclude_id: int | None = None) -> list[InferenceInstance]:
    """Return RUNNING on_demand instances ordered oldest activity first."""
    rows = InferenceInstance.objects.filter(status="RUNNING").order_by("id")
    candidates: list[InferenceInstance] = []
    grace = timedelta(seconds=eviction_grace_seconds())
    now = datetime.now(timezone.utc)
    for instance in rows:
        if exclude_id is not None and instance.pk == exclude_id:
            continue
        if instance.pk in _reserved_victim_ids:
            continue
        if not is_on_demand_lifecycle(instance.server_config):
            continue
        if is_pinned_lifecycle(instance.server_config):
            continue
        alias = instance_gateway_alias(instance)
        if is_wake_in_progress(alias):
            continue
        if _within_grace_period(instance, now=now, grace=grace):
            continue
        candidates.append(instance)
    candidates.sort(key=instance_activity_at)
    return candidates


def evict_one_lru_instance(*, exclude_id: int | None = None) -> InferenceInstance | None:
    """Stop the least-recently-used evictable on_demand instance, if any."""
    for instance in list_lru_evictable_instances(exclude_id=exclude_id):
        if _stop_planned_victim(instance) is not None:
            return instance
    return None


class NotEnoughMemory(Exception):
    """The files of the model are larger than the free memory. Its message names the models to turn off."""


def ensure_headroom_for_load(pending: InferenceInstance) -> int:
    """Make room for a model that starts, or refuse it. Returns the number of models stopped.

    In this order: everything in memory; the sleeping models that nobody uses stop; the large tables of this
    model stay on the disk, when it has some (MLX-298); then as many experts as needed (MLX-299); it does not start.

    Raises:
        NotEnoughMemory: a model that chats does not fit, even so.
    """
    warning = instance_start_warning(pending)
    if warning:
        logger.warning("Loading %s: %s", pending.model_name, warning)
    choice = memory_choice(pending.server_config)
    tables = _tables(pending)
    has_choice = bool(tables.can_move or tables.experts)
    pending.economy = {"missing": 0, "experts": tables.experts} if has_choice and choice == ECONOMY else {}
    stopped = _evict_for(pending) if lru_eviction_enabled() else 0
    if has_choice and choice != PERFORMANCE:
        pending.economy = _economy(pending, tables, choice)
    pending.save(update_fields=["economy"])
    _refuse_if_too_large(pending)
    return stopped


def _tables(pending: InferenceInstance) -> Tables:
    tables = model_tables(pending.model_name, pending.launch_mode)
    return replace(tables, experts=0) if pending.shared else tables


def _economy(pending: InferenceInstance, tables: Tables, choice: str) -> dict[str, int]:
    """What stays on the disk: the tables first, then only as many experts as needed."""
    full = _footprint(pending, with_memory_choice(pending.server_config, PERFORMANCE))
    needed = full if choice == AUTOMATIC else full - tables.can_move
    free = _free_bytes(needed, lambda: _least(host_available_bytes(), gpu_room_bytes(except_id=pending.pk)))
    missing = 0 if free is None else max(0, full - free)
    if choice == AUTOMATIC and not missing:
        return {}
    experts = min(max(0, missing - tables.can_move), tables.experts)
    logger.info(
        "%s starts in economy: %s MiB are missing, %s MiB of its experts stay on the disk.",
        pending.model_name, missing // 1024**2, experts // 1024**2)
    return {"missing": missing if choice == AUTOMATIC else 0, **({"experts": experts} if experts else {})}


def _needed(pending: InferenceInstance) -> int:
    return _footprint(pending, as_it_starts(pending))


def _footprint(instance: InferenceInstance, config: dict[str, Any] | None) -> int:
    return int(part_here(instance) * estimate_instance_footprint_bytes(instance.model_name, config, launch_mode=instance.launch_mode))


def _least(*sizes: int | None) -> int | None:
    return min((size for size in sizes if size is not None), default=None)


def _free_bytes(needed: int, read: Callable[[], int | None]) -> int | None:
    """What is free. macOS takes a moment to give back the memory of a model that has just stopped."""
    for _ in range(_SECONDS_TO_FREE_MEMORY):
        free = read()
        if free is None or free >= needed:
            return free
        time.sleep(1)
    return read()


def _refuse_if_too_large(pending: InferenceInstance) -> None:
    """Counts the files only. When just the room for long conversations is missing, the model starts as before."""
    if pending.launch_mode not in ("TEXT", "MULTIMODAL") or pending.shared:
        return
    needed = _files_in_memory(pending)
    if not needed:
        return
    # The reserve is for the other apps: a model that fits without it can start.
    free = _free_bytes(needed, lambda: None if (size := host_available_bytes()) is None else size + memory_reserve_bytes())
    if free is not None and free < needed:
        raise NotEnoughMemory(_refusal(pending, needed, free))


def _files_in_memory(pending: InferenceInstance) -> int:
    try:
        size = get_model_folder_size_bytes(pending.model_name) or 0
    except (OSError, ValueError):
        return 0
    return size - bytes_on_disk(pending.model_name, as_it_starts(pending), pending.launch_mode)


def _refusal(pending: InferenceInstance, needed: int, free: int) -> str:
    running = InferenceInstance.every.filter(status__in=("RUNNING", "LOADING")).exclude(pk=pending.pk)
    names, freed = [], 0
    for size, name in sorted(((_footprint(other, as_it_runs(other)), other.model_name) for other in running), reverse=True):
        if free + freed >= needed:
            break
        names.append(name)
        freed += size
    advice = f"Turn off {' and '.join(names)} first." if free + freed >= needed else (
        f"Even without {' and '.join(names)}, it would not fit." if names else "Close other apps, or choose a smaller model.")
    if memory_choice(pending.server_config) == PERFORMANCE and (_tables(pending).can_move or _tables(pending).experts):
        advice += " Or choose Economy for it."
    return f"Not enough memory: {pending.model_name} needs {needed / 1024**3:.0f} GB, and {free / 1024**3:.0f} GB is free. {advice}"


def _evict_for(pending: InferenceInstance) -> int:
    """Stop the models that nobody uses until this one fits. Victims are chosen one load at a time, and stop outside the lock."""
    needed = _needed(pending)
    with _eviction_lock:
        plan = _plan_evictions(pending, needed=needed)
    if plan is None:
        return 0

    stopped = 0
    for victim in plan["victims"]:
        try:
            if _stop_planned_victim(victim) is not None:
                stopped += 1
        finally:
            _release_victim_reservation(victim.pk)
    available = host_available_bytes()
    if stopped:
        logger.info(
            "LRU eviction freed %s instance(s) before loading %s (need≈%s MiB)", stopped, pending.model_name, needed // 1024**2)
    if available is not None and available < needed:
        logger.warning(
            "%s may be short of memory (need≈%s MiB, available≈%s MiB) after %s eviction(s)",
            pending.model_name, needed // 1024**2, available // 1024**2, stopped,
        )
    return stopped


def _plan_evictions(
    pending: InferenceInstance,
    *,
    needed: int,
) -> dict[str, object] | None:
    available = host_available_bytes()
    if available is None:
        logger.debug("Skipping LRU eviction: host available memory unknown")
        return None

    from orchestrator.server_manager import is_stop_in_progress

    victims: list[InferenceInstance] = []
    projected = available
    for candidate in list_lru_evictable_instances(exclude_id=pending.pk):
        if projected >= needed or len(victims) >= _MAX_EVICTIONS_PER_LOAD:
            break
        if is_stop_in_progress(candidate):
            continue
        victims.append(candidate)
        _reserved_victim_ids.add(candidate.pk)
        projected += _footprint(candidate, as_it_runs(candidate))
    return {"victims": victims, "available": available}


def _release_victim_reservation(instance_id: int) -> None:
    with _eviction_lock:
        _reserved_victim_ids.discard(instance_id)


def _stop_planned_victim(instance: InferenceInstance) -> InferenceInstance | None:
    from orchestrator.instance_locks import InstanceSlotBusy
    from orchestrator.server_manager import is_stop_in_progress, stop_instance

    if is_stop_in_progress(instance):
        return None
    alias = instance_gateway_alias(instance)
    try:
        # Non-blocking: the loader already holds its own slot; waiting on a
        # victim's slot could deadlock with a symmetric eviction.
        stop_instance(
            instance,
            desired_state=InferenceInstance.DESIRED_STATE_STOPPED,
            blocking=False,
        )
        clear_gateway_route_cache()
        logger.info(
            "LRU-evicted instance %s (alias=%s) on port %s to free memory",
            instance.model_name,
            alias,
            instance.port,
        )
        return instance
    except InstanceSlotBusy:
        return None
    except Exception:
        logger.exception(
            "LRU eviction failed for instance %s (alias=%s)",
            instance.model_name,
            alias,
        )
        return None


def _within_grace_period(
    instance: InferenceInstance,
    *,
    now: datetime,
    grace: timedelta,
) -> bool:
    if grace.total_seconds() <= 0:
        return False
    activity = instance_activity_at(instance)
    if activity.tzinfo is None:
        activity = activity.replace(tzinfo=timezone.utc)
    return (now - activity) < grace
