"""Change the options of a server from the Models page, running or not."""

from __future__ import annotations

from typing import Any

from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.instance_background import restart_instance_in_background
from orchestrator.instance_locks import USER_ACTION_SLOT_WAIT_SECONDS, instance_slot_lock
from orchestrator.models import InferenceInstance
from orchestrator.server_config_schema import validate_and_normalize_server_config
from orchestrator.server_manager import LaunchMode, stop_instance, update_stopped_instance


def change_options(
    instance: InferenceInstance,
    *,
    port: int | None,
    launch_mode: LaunchMode | None,
    server_config: dict[str, Any],
    restart: bool,
) -> None:
    """Save new options. A running server is stopped first, only when it restarts afterwards.

    Raises:
        ValueError: refused options, or a running server without ``restart``.
        InstanceSlotBusy: another start or stop is in progress.
    """
    was_active = instance.status in ("RUNNING", "LOADING")
    if was_active and restart:
        # The intent to run is kept: the server comes back even if the options are refused.
        stop_instance(instance, timeout_seconds=USER_ACTION_SLOT_WAIT_SECONDS)
    try:
        update_stopped_instance(instance, port=port, launch_mode=launch_mode, server_config=server_config)
    except Exception:
        if was_active and restart:
            restart_instance_in_background(instance)
        raise
    instance.refresh_from_db()
    if restart:
        restart_instance_in_background(instance)


def change_lifecycle(instance: InferenceInstance, mode: str, idle_minutes: str) -> None:
    """Choose what happens when the model is not used. Nothing has to restart for it.

    Raises:
        ValueError: unknown choice, or a number of minutes out of range.
        InstanceSlotBusy: a start or stop is in progress.
    """
    with instance_slot_lock(instance.port, timeout_seconds=USER_ACTION_SLOT_WAIT_SECONDS):
        instance.refresh_from_db()
        config = dict(instance.server_config or {})
        ops = {**(config.get("ops") or {}), "lifecycle_mode": mode}
        if idle_minutes:
            ops["idle_minutes"] = idle_minutes
        instance.server_config = validate_and_normalize_server_config(
            instance.launch_mode, {**config, "ops": ops}, instance.model_name
        )
        instance.save(update_fields=["server_config"])
    clear_gateway_route_cache()
