"""Replace the real model behind a configuration. Its names, and all that belongs to them, stay (MLX-223).

When there is room for both models, the new one first starts beside the former one, in a second row
(``stand_in_for``) that takes the requests as soon as it answers. The former model finishes its requests and
stops. The new one then starts at the usual port, and the second row goes away.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from django.conf import settings
from django.utils import timezone

from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.gateway_aliases import instance_gateway_alias
from orchestrator.gpu_memory import gpu_room_bytes
from orchestrator.instance_background import run_with_handoff
from orchestrator.instance_eviction import eviction_grace_seconds
from orchestrator.instance_health import why_no_answer
from orchestrator.instance_locks import USER_ACTION_SLOT_WAIT_SECONDS, SlotLockHandoff
from orchestrator.memory_choice import as_it_runs
from orchestrator.memory_pressure import estimate_instance_footprint_bytes, host_available_bytes
from orchestrator.models import BenchmarkRun, InferenceInstance, ModelReplacement
from orchestrator.replacement_choice import Choice, former_model
from orchestrator.server_manager import (
    delete_instance,
    launch_stand_in,
    restart_instance,
    stop_instance,
)

logger = logging.getLogger(__name__)

_POLL_SECONDS = 1.0
_INTERRUPTED = "Nadir stopped during the change."


def keeps_answering(instance: InferenceInstance, choice: Choice) -> bool:
    """Whether the names answer during the whole change: the memory holds the two models."""
    rooms = [room for room in (host_available_bytes(), gpu_room_bytes()) if room is not None]
    if instance.status != "RUNNING" or not rooms:
        return False
    new = estimate_instance_footprint_bytes(choice.model, choice.config, launch_mode=choice.mode)
    former = estimate_instance_footprint_bytes(
        instance.model_name, as_it_runs(instance), launch_mode=instance.launch_mode
    )
    # Once the former one has stopped, the new one is there twice for a moment.
    return min(rooms) >= max(new, 2 * new - former)


def start_replacement(instance: InferenceInstance, choice: Choice) -> None:
    """Replace the model in the background. ``last_replacement`` tells how it ends.

    Raises:
        InstanceSlotBusy: a start, a stop or another change is in progress.
    """
    handoff = SlotLockHandoff(instance.port, timeout_seconds=USER_ACTION_SLOT_WAIT_SECONDS)
    try:
        instance.refresh_from_db()
        change = ModelReplacement.objects.create(
            instance=instance, new_model=choice.model, former_model=instance.model_name,
            former_mode=instance.launch_mode, former_config=instance.server_config,
        )
    except Exception:
        handoff.release()
        raise
    run_with_handoff(handoff, lambda: _replace(change, choice), name=f"nadir-replace-{instance.port}")


def _replace(change: ModelReplacement, choice: Choice) -> None:
    instance = change.instance
    was_active = instance.status in ("RUNNING", "LOADING")
    stand_in, problem = None, ""
    try:
        if keeps_answering(instance, choice):
            stand_in = launch_stand_in(instance, choice.model, choice.mode, choice.config)
            _wait_until_quiet(instance)
        _change_model(instance, change, choice)
        if not was_active:
            stop_instance(instance, desired_state=InferenceInstance.DESIRED_STATE_STOPPED)
        # The past measures are those of the former model.
        BenchmarkRun.objects.filter(instance=instance).update(instance=None, model_id=change.former_model)
    except Exception as error:
        logger.exception("The model of port %s was not replaced", instance.port)
        problem = str(error) or type(error).__name__
    if stand_in is not None:
        _end(stand_in)
    # Only now: until here, another change would be refused.
    _finish(change, ModelReplacement.FAILED if problem else ModelReplacement.DONE, problem)


def _end(stand_in: InferenceInstance) -> None:
    try:
        _wait_until_quiet(stand_in)
        delete_instance(stand_in)
    except Exception:  # The next start of Nadir removes it.
        logger.exception("The second server of port %s did not stop", stand_in.port)


def _change_model(instance: InferenceInstance, change: ModelReplacement, choice: Choice) -> None:
    """Stop the former model and start the new one. The former one comes back when this fails."""
    former_state = instance.desired_state
    stop_instance(instance)
    try:
        _put(instance, choice)
        restart_instance(instance)
        instance.refresh_from_db()
        if problem := why_no_answer(instance):
            raise RuntimeError(problem)
    except Exception:
        stop_instance(instance)
        _put(instance, former_model(change))
        if former_state == InferenceInstance.DESIRED_STATE_RUNNING:
            restart_instance(instance, automatic=True)
        else:
            InferenceInstance.objects.filter(pk=instance.pk).update(desired_state=former_state)
        raise


def _put(instance: InferenceInstance, choice: Choice) -> None:
    instance.model_name, instance.launch_mode, instance.server_config = choice.model, choice.mode, choice.config
    instance.save(update_fields=["model_name", "launch_mode", "server_config"])
    clear_gateway_route_cache()


def _wait_until_quiet(instance: InferenceInstance) -> None:
    """Wait for the end of the requests in progress: the gateway notes each of them again and again."""
    since = timezone.now()
    quiet, deadline = eviction_grace_seconds(), time.monotonic() + settings.NADIR_GATEWAY_PROXY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        used = InferenceInstance.every.values_list("last_used_at", flat=True).get(pk=instance.pk)
        if (timezone.now() - max(used or since, since)).total_seconds() >= quiet:
            return
        time.sleep(_POLL_SECONDS)


def _finish(change: ModelReplacement, state: str, problem: str = "") -> None:
    change.state, change.problem = state, problem
    change.save(update_fields=["state", "problem"])


def last_replacement(instance: InferenceInstance) -> ModelReplacement | None:
    return instance.replacements.first()


def last_done(instance: InferenceInstance) -> ModelReplacement | None:
    """The one that ``Go back`` undoes."""
    return instance.replacements.filter(state=ModelReplacement.DONE).first()


def end_interrupted_replacements() -> None:
    """At the start of Nadir: nobody goes on with a change that was in progress."""
    for stand_in in InferenceInstance.every.filter(stand_in_for__isnull=False):
        delete_instance(stand_in)
    for change in ModelReplacement.objects.filter(state=ModelReplacement.WORKING).select_related("instance"):
        is_done = change.instance.model_name == change.new_model
        _finish(change, ModelReplacement.DONE if is_done else ModelReplacement.FAILED, "" if is_done else _INTERRUPTED)


def names_of(instance: InferenceInstance) -> dict[str, Any]:
    """What the page says that stays."""
    config = instance.server_config or {}
    return {
        "name": instance_gateway_alias(instance), "others": config.get("gateway_aliases") or [],
        "specialized": [item["name"] for item in config.get("specialized") or []],
    }
