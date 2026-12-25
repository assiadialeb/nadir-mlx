"""Wake on demand and instance readiness for the Nadir gateway (MLX-38 / MLX-40)."""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING

from django.conf import settings
from django.utils import timezone

from orchestrator.env_utils import env_str

from orchestrator.gateway.caller import unknown_model
from orchestrator.gateway.router import GatewayRouteError, GatewayTarget
from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.gateway_aliases import find_instance_by_gateway_alias, instance_gateway_alias, normalize_gateway_alias
from orchestrator.instance_health import probe_http_health
from orchestrator.instance_locks import instance_slot_lock, is_slot_lock_held_elsewhere
from orchestrator.lifecycle_selectors import (
    is_on_demand_lifecycle,
    speculative_wake_enabled,
)
from orchestrator.server_manager import is_instance_process, start_instance
from orchestrator.specialized_models import find_specialized

if TYPE_CHECKING:
    from datetime import datetime

    from orchestrator.models import InferenceInstance

logger = logging.getLogger(__name__)

_WAKE_LOCKS: dict[str, threading.Lock] = {}
_WAKE_LOCKS_GUARD = threading.Lock()
_SPECULATIVE_WAKE_STARTED: set[str] = set()
_SPECULATIVE_WAKE_GUARD = threading.Lock()


def gateway_wake_timeout_seconds() -> float:
    """Max seconds to wait for an on_demand instance to become ready after wake."""
    raw = env_str("NADIR_GATEWAY_WAKE_TIMEOUT_SECONDS", "")
    if not raw:
        return float(settings.NADIR_GATEWAY_WAKE_TIMEOUT_SECONDS)
    try:
        return max(1.0, float(raw))
    except ValueError:
        return float(settings.NADIR_GATEWAY_WAKE_TIMEOUT_SECONDS)


def gateway_wake_poll_interval_seconds() -> float:
    """Polling interval while waiting for a waking instance."""
    raw = env_str("NADIR_GATEWAY_WAKE_POLL_INTERVAL_SECONDS", "")
    if not raw:
        return float(settings.NADIR_GATEWAY_WAKE_POLL_INTERVAL_SECONDS)
    try:
        return max(0.1, float(raw))
    except ValueError:
        return float(settings.NADIR_GATEWAY_WAKE_POLL_INTERVAL_SECONDS)


def _wake_lock_for_alias(alias: str) -> threading.Lock:
    alias_key = normalize_gateway_alias(alias).casefold()
    with _WAKE_LOCKS_GUARD:
        lock = _WAKE_LOCKS.get(alias_key)
        if lock is None:
            lock = threading.Lock()
            _WAKE_LOCKS[alias_key] = lock
        return lock


def is_wake_in_progress(alias: str) -> bool:
    """Return True when a gateway wake singleflight lock is held for the alias."""
    alias_key = normalize_gateway_alias(alias).casefold()
    with _WAKE_LOCKS_GUARD:
        lock = _WAKE_LOCKS.get(alias_key)
    return bool(lock and lock.locked())


def _gateway_target_from_instance(instance: InferenceInstance) -> GatewayTarget:
    from orchestrator.gateway.selectors import _gateway_target_from_instance as build_target

    return build_target(instance)


def _instance_is_ready(instance: InferenceInstance) -> bool:
    return instance.status == "RUNNING" and probe_http_health(instance)


def _route_error_unavailable(alias: str, *, detail: str = "") -> GatewayRouteError:
    suffix = f" {detail}" if detail else ""
    return GatewayRouteError(
        status_code=503,
        code="model_unavailable",
        message=f"Instance '{alias}' is not ready.{suffix}".strip(),
    )


def _route_error_wake_timeout(alias: str) -> GatewayRouteError:
    return GatewayRouteError(
        status_code=503,
        code="model_waking_timeout",
        message=(
            f"Instance '{alias}' did not become ready within "
            f"{int(gateway_wake_timeout_seconds())} seconds."
        ),
    )


def _ready_target(instance: InferenceInstance) -> GatewayTarget:
    clear_gateway_route_cache()
    return _gateway_target_from_instance(instance)


def _wait_until_ready(instance: InferenceInstance, alias: str) -> GatewayTarget:
    """Wait for another actor's start; the starter owns the row, we only observe it."""
    deadline = time.monotonic() + gateway_wake_timeout_seconds()
    poll_seconds = gateway_wake_poll_interval_seconds()

    while time.monotonic() < deadline:
        instance.refresh_from_db()
        if instance.status == "FAILED":
            raise _route_error_unavailable(alias, detail="Startup failed.")
        if instance.status == "STOPPED":
            raise _route_error_unavailable(alias, detail="Instance stopped during wake.")
        if _instance_is_ready(instance):
            return _ready_target(instance)
        time.sleep(poll_seconds)

    raise _route_error_wake_timeout(alias)


def _is_loading_elsewhere(instance: InferenceInstance) -> bool:
    """True when a live start is in flight (lock held or orphan process still loading)."""
    if instance.status != "LOADING":
        return False
    return is_slot_lock_held_elsewhere(instance.port) or is_instance_process(
        instance.pid, instance.port
    )


def _wake_on_demand_instance(instance: InferenceInstance, alias: str) -> GatewayTarget:
    if not is_on_demand_lifecycle(instance.server_config):
        from orchestrator.lifecycle_selectors import (
            LIFECYCLE_MODE_MANUAL,
            get_lifecycle_mode,
        )

        mode = get_lifecycle_mode(instance.server_config)
        detail = (
            "Instance is stopped and lifecycle_mode is manual. Start it from the Servers UI."
            if mode == LIFECYCLE_MODE_MANUAL
            else "Instance is stopped and lifecycle_mode is always_on."
        )
        raise _route_error_unavailable(alias, detail=detail)

    try:
        with instance_slot_lock(instance.port, timeout_seconds=gateway_wake_timeout_seconds()):
            # The model behind this name can change while we wait.
            instance.refresh_from_db()
            start_instance(
                instance.model_name,
                instance.port,
                instance.launch_mode,
                instance.server_config,
                slot_timeout_seconds=gateway_wake_timeout_seconds(),
            )
    except (OSError, RuntimeError, ValueError) as exc:
        clear_gateway_route_cache()
        raise _route_error_unavailable(alias, detail=str(exc)) from exc

    instance.refresh_from_db()
    clear_gateway_route_cache()
    if _instance_is_ready(instance):
        return _ready_target(instance)
    return _wait_until_ready(instance, alias)


def _ensure_under_wake_lock(instance: InferenceInstance, alias: str) -> GatewayTarget:
    instance.refresh_from_db()
    if _instance_is_ready(instance):
        return _gateway_target_from_instance(instance)

    # Flag cold-start for gateway telemetry (wake / loading wait).
    try:
        from orchestrator.gateway.request_timing import get_active_collector

        collector = get_active_collector()
        if collector is not None:
            collector.mark_wake(0.0, cold_start=True)
    except Exception:
        pass

    if _is_loading_elsewhere(instance):
        return _wait_until_ready(instance, alias)

    # STOPPED / FAILED, or a stale LOADING row whose starter died before spawning.
    if instance.status in ("STOPPED", "FAILED", "LOADING"):
        return _wake_on_demand_instance(instance, alias)

    raise _route_error_unavailable(alias, detail=f"Status is {instance.status.lower()}.")


def touch_instance_last_used_at(instance_id: int) -> None:
    """Record gateway activity for idle offload (MLX-42)."""
    from orchestrator.models import InferenceInstance

    InferenceInstance.every.filter(pk=instance_id).update(last_used_at=timezone.now())


def instance_activity_at(instance: InferenceInstance) -> datetime:
    """Return the timestamp used for idle offload / LRU activity ordering.

    Prefer ``last_used_at``. For a RUNNING instance without that stamp, use
    ``now`` so we never treat ``created_at`` as multi-day idle after a fresh
    start. ``stopped_at`` / ``created_at`` remain fallbacks for stopped rows.
    """
    if instance.last_used_at is not None:
        return instance.last_used_at
    if instance.status == "RUNNING":
        return timezone.now()
    if instance.stopped_at is not None:
        return instance.stopped_at
    return instance.created_at


def make_ready(instance: InferenceInstance, alias: str) -> GatewayTarget:
    """What answers for this model: the engine of this Mac, those of several Macs, or this one after a wake."""
    if not instance.mac_id:
        instance.refresh_from_db()
    is_ready = not instance.mac_id and _instance_is_ready(instance)
    if rows := _helpers_for(instance, is_ready=is_ready):
        from orchestrator.gateway.selectors import on_macs

        return on_macs(_gateway_target_from_instance(instance), instance.pk, rows)
    if is_ready:
        return _gateway_target_from_instance(instance)
    if instance.mac_id:
        raise _route_error_unavailable(alias)  # Its Mac does not answer.
    return _wake_here(instance, alias)


def _wake_here(instance: InferenceInstance, alias: str) -> GatewayTarget:
    with _wake_lock_for_alias(alias):
        return _ensure_under_wake_lock(instance, alias)


def _helpers_for(instance: InferenceInstance, *, is_ready: bool) -> list[InferenceInstance]:
    """A Mac that must load the model is used only when no other can answer, and this one cannot wake it."""
    rows = instance.engines_of_helpers()
    ready = [row for row in rows if row.status == "RUNNING"]
    can_wake = not instance.mac_id and is_on_demand_lifecycle(instance.server_config)
    return ready or ([] if is_ready or can_wake else rows)


def engines_instead(number: int, stopped: int) -> list[GatewayTarget]:
    """The engines for a request whose engine stopped. This Mac wakes its model when no other has it."""
    from orchestrator.gateway.selectors import engines_of
    from orchestrator.models import InferenceInstance

    if found := engines_of(number, without=stopped):
        return found
    row = InferenceInstance.objects.filter(pk=number).exclude(pk=stopped).first()
    try:
        return [_wake_here(row, instance_gateway_alias(row))] if row else []
    except GatewayRouteError:
        return []


def ensure_instance_ready(alias: str) -> GatewayTarget:
    """Wake on_demand instances when needed and return a routable gateway target."""
    from orchestrator.gateway.selectors import target_for_name

    cleaned = normalize_gateway_alias(alias)
    if not cleaned:
        raise GatewayRouteError(
            status_code=400,
            code="invalid_model",
            message="The model field is required.",
        )

    instance = find_instance_by_gateway_alias(cleaned)
    if instance is None:
        raise unknown_model(cleaned)

    target = make_ready(instance, cleaned)
    special = find_specialized(instance.server_config, cleaned)
    return target_for_name(target, instance, special.name) if special else target


def _wants_speculative_wake(instance: InferenceInstance) -> bool:
    """True for a stopped on_demand instance that allows speculative wakes.

    Discovery probes are not usage: clients polling /v1/models must not pin a
    model in memory; the real request refreshes last_used_at.
    """
    return (
        speculative_wake_enabled(instance.server_config)
        and is_on_demand_lifecycle(instance.server_config)
        and instance.status in ("STOPPED", "FAILED", "LOADING")
    )


def maybe_speculative_wake(alias: str) -> None:
    """Best-effort background wake for stopped on_demand instances (MLX-126).

    Triggered by discovery probes (``GET /v1/models/{id}``, Ollama ``/api/show``)
    when ``ops.speculative_wake`` is enabled. Never raises to callers.
    """
    cleaned = normalize_gateway_alias(alias)
    if not cleaned:
        return
    instance = find_instance_by_gateway_alias(cleaned)
    if instance is None or not _wants_speculative_wake(instance):
        return

    alias_key = cleaned.casefold()
    with _SPECULATIVE_WAKE_GUARD:
        if alias_key in _SPECULATIVE_WAKE_STARTED and is_wake_in_progress(cleaned):
            return
        _SPECULATIVE_WAKE_STARTED.add(alias_key)

    def _run() -> None:
        try:
            ensure_instance_ready(cleaned)
        except GatewayRouteError as exc:
            logger.info(
                "Speculative wake for %s ended with %s: %s",
                cleaned,
                exc.code,
                exc.message,
            )
        except Exception:
            logger.exception("Speculative wake failed for %s", cleaned)
        finally:
            with _SPECULATIVE_WAKE_GUARD:
                _SPECULATIVE_WAKE_STARTED.discard(alias_key)

    threading.Thread(
        target=_run,
        name=f"nadir-speculative-wake-{alias_key[:24]}",
        daemon=True,
    ).start()
