"""Background health polling and optional auto-restart."""

from __future__ import annotations

import logging
import threading
import time
from datetime import timedelta, timezone as dt_timezone
from typing import Any

import psutil
from django.conf import settings
from django.utils import timezone
from django.utils.dateparse import parse_datetime

from orchestrator.instance_health import refresh_all_instance_health, should_skip_watchdog
from orchestrator.instance_locks import InstanceSlotBusy
from orchestrator.lifecycle_selectors import is_manual_lifecycle
from orchestrator.macs.shared import waits
from orchestrator.model_utils import resolve_log_file_path
from orchestrator.models import InferenceInstance
from orchestrator.models_folder import unavailable_reason
from orchestrator.process_state import OncePerProcess
from orchestrator.server_manager import is_stop_in_progress, restart_instance, stop_instance
from orchestrator.start_failure import note_in_log

logger = logging.getLogger(__name__)

_watchdog = OncePerProcess()
_models_were_unavailable = threading.Event()
# Between two full checks, how often to look only at the processes of the engines (MLX-258).
_LOOK_SECONDS = 2
# A model that worked this long gets all its tries again.
_WORKED_WELL = timedelta(hours=1)
# For a shared model, a cable that moves is no defect: only a model that stops at once uses up its tries.
_SHARED_WORKED_WELL = timedelta(minutes=1)


def _ops_config(instance: InferenceInstance) -> dict[str, Any]:
    return dict((instance.server_config or {}).get("ops") or {})


def _auto_restart_enabled(instance: InferenceInstance) -> bool:
    ops = _ops_config(instance)
    if ops.get("auto_restart") is True:
        return True
    return bool((instance.server_config or {}).get("auto_restart"))


def _max_restart_retries(instance: InferenceInstance) -> int:
    ops = _ops_config(instance)
    raw = ops.get("auto_restart_max_retries", instance.server_config.get("auto_restart_max_retries", 3))
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 3


def _restart_backoff_seconds(attempt: int) -> int:
    base = int(getattr(settings, "INSTANCE_AUTO_RESTART_BACKOFF_SECONDS", 30))
    return min(base * (2 ** max(0, attempt - 1)), 600)


def _is_restart_frozen(instance: InferenceInstance) -> bool:
    ops = _ops_config(instance)
    frozen_until = ops.get("restart_frozen_until")
    if not frozen_until:
        return False
    try:
        frozen_at = timezone.datetime.fromisoformat(str(frozen_until).replace("Z", "+00:00"))
        if timezone.is_naive(frozen_at):
            frozen_at = timezone.make_aware(frozen_at, dt_timezone.utc)
        return timezone.now() < frozen_at
    except ValueError:
        return False


def _restart_attempts(instance: InferenceInstance) -> int:
    ops = _ops_config(instance)
    last = parse_datetime(str(ops.get("last_restart_at") or ""))
    worked_well = _SHARED_WORKED_WELL if instance.shared else _WORKED_WELL
    if last and instance.stopped_at and instance.stopped_at - last >= worked_well:
        return 0
    return int(ops.get("restart_attempts") or 0)


def _persist_restart_ops(
    instance: InferenceInstance,
    updates: dict[str, Any],
    *,
    remove: tuple[str, ...] = (),
) -> None:
    """Merge restart bookkeeping into the latest ``ops`` (UI edits must not be lost)."""
    instance.refresh_from_db(fields=["server_config"])
    config = dict(instance.server_config or {})
    ops = dict(config.get("ops") or {})
    ops.update(updates)
    for key in remove:
        ops.pop(key, None)
    config["ops"] = ops
    instance.server_config = config
    instance.save(update_fields=["server_config"])


def _is_auto_restart_candidate(instance: InferenceInstance) -> bool:
    """Only unexpected failures of instances the operator wants running."""
    if instance.status != "FAILED":
        return False
    if instance.desired_state != InferenceInstance.DESIRED_STATE_RUNNING:
        return False
    if is_stop_in_progress(instance) or is_manual_lifecycle(instance.server_config):
        return False
    # A shared model stops when a cable moves or a Mac sleeps: it always comes back.
    return (_auto_restart_enabled(instance) or bool(instance.shared)) and not _is_restart_frozen(instance)


def _wait_for_its_macs(instance: InferenceInstance) -> bool:
    """True while a Mac that shares this model is away: a start would fail and count as an attempt."""
    away = [] if is_manual_lifecycle(instance.server_config) else [wait.mac for wait in waits(instance)]
    if away and _ops_config(instance).get("waits_for") != away:
        names = " and ".join(away)
        note_in_log(resolve_log_file_path(instance.model_name, instance.port), f"It waits for {names}, then starts again.")
        _persist_restart_ops(instance, {"waits_for": away}, remove=("restart_attempts", "restart_frozen_until"))
    return bool(away)


def _attempt_auto_restart(instance: InferenceInstance) -> None:
    if _wait_for_its_macs(instance):
        return
    if not _is_auto_restart_candidate(instance):
        return

    attempts = _restart_attempts(instance)
    if attempts >= _max_restart_retries(instance):
        logger.warning(
            "Auto-restart frozen for instance %s on port %s after %s attempts",
            instance.model_name,
            instance.port,
            attempts,
        )
        frozen_until = timezone.now() + timedelta(hours=1)
        _persist_restart_ops(instance, {"restart_frozen_until": frozen_until.isoformat()})
        return

    try:
        restart_instance(instance, automatic=True, wait_for_slot=False)
    except InstanceSlotBusy:
        return
    except Exception as exc:
        logger.exception(
            "Auto-restart failed for instance %s on port %s: %s",
            instance.model_name,
            instance.port,
            exc,
        )
        backoff = timedelta(seconds=_restart_backoff_seconds(attempts + 1))
        _persist_restart_ops(
            instance,
            {
                "restart_attempts": attempts + 1,
                "last_restart_at": timezone.now().isoformat(),
                "last_restart_error": str(exc),
                "restart_frozen_until": (timezone.now() + backoff).isoformat(),
            },
            remove=("waits_for",),
        )
        return

    _persist_restart_ops(
        instance,
        {
            "restart_attempts": attempts + 1,
            "last_restart_at": timezone.now().isoformat(),
        },
        remove=("restart_frozen_until", "waits_for"),
    )
    logger.info(
        "Auto-restarted instance %s on port %s (attempt %s)",
        instance.model_name,
        instance.port,
        attempts + 1,
    )


def _fail_orphaned_benchmarks() -> None:
    from orchestrator.benchmark_service import fail_orphaned_benchmark_runs

    interrupted = fail_orphaned_benchmark_runs()
    if interrupted:
        logger.warning("Marked %s orphaned benchmark run(s) as FAILED", interrupted)


def _converge_stop_intent(instance: InferenceInstance) -> None:
    """Stop an active row whose operator intent is ``stopped``.

    Covers user stops queued while the slot was briefly held (health probe,
    start finishing between its last cancel check and RUNNING).
    """
    if is_stop_in_progress(instance):
        return
    try:
        stop_instance(
            instance,
            desired_state=InferenceInstance.DESIRED_STATE_STOPPED,
            blocking=False,
        )
    except InstanceSlotBusy:
        return
    except RuntimeError as exc:
        logger.warning("Queued stop failed for %s on port %s: %s", instance.model_name, instance.port, exc)
        return
    logger.info("Applied queued stop for %s on port %s", instance.model_name, instance.port)


def _converge_stopped_intents() -> None:
    pending_stops = InferenceInstance.objects.filter(
        status__in=("LOADING", "RUNNING"),
        desired_state=InferenceInstance.DESIRED_STATE_STOPPED,
    )
    for instance in pending_stops:
        _converge_stop_intent(instance)


def _wait_for_models_folder() -> bool:
    """True while no model can start: a restart would fail and count as an attempt.

    Always-on servers start again when the folder is back.
    """
    if unavailable_reason():
        _models_were_unavailable.set()
        return True
    if _models_were_unavailable.is_set():
        from orchestrator.startup_reconcile import reconcile_instances_on_startup

        _models_were_unavailable.clear()
        reconcile_instances_on_startup()
    return False


def run_watchdog_cycle() -> None:
    """Health pass, queued-stop convergence, then auto-restart for eligible instances."""
    refresh_all_instance_health()
    _converge_stopped_intents()
    if _wait_for_models_folder():
        _fail_orphaned_benchmarks()
        return
    candidates = InferenceInstance.objects.filter(
        status="FAILED",
        desired_state=InferenceInstance.DESIRED_STATE_RUNNING,
    )
    for instance in candidates:
        _attempt_auto_restart(instance)
    _fail_orphaned_benchmarks()


def _has_ended(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True
    except psutil.Error:
        return False


def _wait_for_next_cycle(seconds: float) -> None:
    """Wait, but not when an engine ended: its model must come back soon."""
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        time.sleep(min(left, _LOOK_SECONDS))
        running = InferenceInstance.objects.filter(status="RUNNING", pid__isnull=False)
        if any(_has_ended(pid) for pid in running.values_list("pid", flat=True)):
            return


def _watchdog_loop() -> None:
    from orchestrator.background_startup import wait_until_apps_ready

    wait_until_apps_ready()
    interval = int(getattr(settings, "INSTANCE_HEALTH_CHECK_INTERVAL_SECONDS", 30))
    while True:
        try:
            run_watchdog_cycle()
        except Exception:
            logger.exception("Instance watchdog cycle failed")
        try:
            _wait_for_next_cycle(interval)
        except Exception:
            logger.exception("The engines could not be watched")
            time.sleep(interval)


def start_watchdog_if_needed() -> None:
    """Start a daemon thread for periodic health checks (once per process)."""
    from django.conf import settings

    if not getattr(settings, "INSTANCE_WATCHDOG_ENABLED", True):
        return
    if should_skip_watchdog():
        return
    with _watchdog.lock:
        if _watchdog.done:
            return
        import os
        import sys

        if "runserver" in sys.argv and os.environ.get("RUN_MAIN") != "true":
            return
        _watchdog.done = True
        thread = threading.Thread(target=_watchdog_loop, name="mlx-instance-watchdog", daemon=True)
        thread.start()
        logger.info("Instance watchdog started (interval=%ss)", getattr(settings, "INSTANCE_HEALTH_CHECK_INTERVAL_SECONDS", 30))
