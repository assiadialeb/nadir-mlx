"""Restore always_on instances after process or host restart."""

from __future__ import annotations

import logging
import os
import sys
import threading

from orchestrator.background_startup import wait_until_apps_ready
from orchestrator.instance_health import refresh_all_instance_health, should_skip_watchdog
from orchestrator.lifecycle_selectors import (
    LIFECYCLE_MODE_ALWAYS_ON,
    get_lifecycle_mode,
)
from orchestrator.instance_locks import InstanceSlotBusy
from orchestrator.model_replacement import end_interrupted_replacements
from orchestrator.models import InferenceInstance
from orchestrator.models_folder import unavailable_reason
from orchestrator.process_state import OncePerProcess
from orchestrator.server_manager import is_stop_in_progress, restart_instance

logger = logging.getLogger(__name__)

_reconcile = OncePerProcess()
_RESTARTABLE_STATUSES = ("FAILED", "STOPPED")


def _should_restore_on_startup(instance: InferenceInstance) -> bool:
    """Return True for always_on instances that were running before the restart.

    An operator stop persists ``desired_state=stopped`` and is never undone here.
    """
    if get_lifecycle_mode(instance.server_config) != LIFECYCLE_MODE_ALWAYS_ON:
        return False
    if instance.desired_state != InferenceInstance.DESIRED_STATE_RUNNING:
        return False
    if instance.status not in _RESTARTABLE_STATUSES:
        return False
    if is_stop_in_progress(instance):
        return False
    return True


def _restore_always_on_instance(instance: InferenceInstance) -> bool:
    """Restart one always_on instance; return True when a restart was attempted."""
    try:
        restart_instance(instance, automatic=True, wait_for_slot=False)
        logger.info(
            "Startup reconcile restored always_on instance %s on port %s",
            instance.model_name,
            instance.port,
        )
        return True
    except InstanceSlotBusy:
        # UI or gateway already handling this slot.
        return False
    except Exception as exc:
        logger.exception(
            "Startup reconcile failed for instance %s on port %s: %s",
            instance.model_name,
            instance.port,
            exc,
        )
        return False


def reconcile_instances_on_startup() -> dict[str, int]:
    """Reconcile health then restart always_on instances left STOPPED/FAILED.

    On-demand instances are left alone — gateway wake-on-request handles them.
    """
    refresh_all_instance_health()
    reason = unavailable_reason()
    if reason:
        # The watchdog calls this again when the models are back.
        logger.warning("Always-on servers are not started. %s", reason)
        return {"restored": 0, "skipped": InferenceInstance.objects.count(), "failed": 0}

    restored = 0
    skipped = 0
    failed = 0
    for instance in InferenceInstance.objects.all().order_by("id"):
        instance.refresh_from_db()
        if not _should_restore_on_startup(instance):
            skipped += 1
            continue
        if _restore_always_on_instance(instance):
            restored += 1
        else:
            failed += 1

    logger.info(
        "Startup reconcile finished: restored=%s skipped=%s failed=%s",
        restored,
        skipped,
        failed,
    )
    return {"restored": restored, "skipped": skipped, "failed": failed}


def _reconcile_once() -> None:
    wait_until_apps_ready()
    try:
        end_interrupted_replacements()
        reconcile_instances_on_startup()
    except Exception:
        logger.exception("Startup instance reconcile failed")


def start_startup_reconcile_if_needed() -> None:
    """Run always_on restore once in a background thread (same guards as watchdog)."""
    from django.conf import settings

    if not getattr(settings, "INSTANCE_STARTUP_RECONCILE_ENABLED", True):
        return
    if should_skip_watchdog():
        return
    with _reconcile.lock:
        if _reconcile.done:
            return
        if "runserver" in sys.argv and os.environ.get("RUN_MAIN") != "true":
            return
        _reconcile.done = True
        thread = threading.Thread(
            target=_reconcile_once,
            name="mlx-startup-reconcile",
            daemon=True,
        )
        thread.start()
        logger.info("Startup instance reconcile scheduled")
