"""Change the options of a server from the Models page, running or not."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from orchestrator.answer_defaults import CHAT_MODES
from orchestrator.gateway.route_cache import clear_gateway_route_cache
from orchestrator.gateway_aliases import instance_gateway_alias, validate_instance_gateway_aliases
from orchestrator.instance_background import restart_instance_in_background
from orchestrator.instance_locks import USER_ACTION_SLOT_WAIT_SECONDS, instance_slot_lock
from orchestrator.memory_choice import CHOICES, keep_memory_choice, with_memory_choice
from orchestrator.models import InferenceInstance
from orchestrator.monitoring_names import forget_former_names
from orchestrator.protection import checked_names, forget_rule, is_own, keep_names, keep_protection, protection_rules
from orchestrator.specialized_models import tools_of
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
    # They have their own window and page: the options do not send them.
    server_config = keep_memory_choice(keep_names(server_config, instance.server_config), instance.server_config)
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

    def change(config: dict[str, Any]) -> dict[str, Any]:
        ops = {**(config.get("ops") or {}), "lifecycle_mode": mode}
        if idle_minutes:
            ops["idle_minutes"] = idle_minutes
        return {**config, "ops": ops}

    _change_while_running(instance, change)


def change_memory(instance: InferenceInstance, choice: str) -> None:
    """Choose where the large tables of a model are. A model that runs restarts.

    Raises:
        ValueError: unknown choice.
        InstanceSlotBusy: another start or stop is in progress.
    """
    if choice not in CHOICES:
        raise ValueError("Choose Automatic, Performance or Economy.")
    change_options(
        instance, port=None, launch_mode=None, server_config=with_memory_choice(instance.server_config, choice),
        restart=instance.status in ("RUNNING", "LOADING"),
    )


def change_when_not_in_use(instance: InferenceInstance, ops: dict[str, Any]) -> None:
    """All these choices at once. Nothing restarts. Same errors as ``change_lifecycle``."""
    _change_while_running(instance, lambda config: {**config, "ops": ops})


def change_specialized(instance: InferenceInstance, items: Any, *, can_choose_tools: bool = True) -> None:
    """Replace the specialized models. The gateway uses them at the next request: nothing restarts.

    Raises:
        ValueError: refused by its message, or a model that does not chat.
        InstanceSlotBusy: a start or stop is in progress.
    """
    if not isinstance(items, list):
        raise ValueError("The specialized models must be a list.")

    def change(before: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not can_choose_tools:
            _check_same_tools(items, before)
        return items

    edit_specialized(instance, change)


def _check_same_tools(items: list[Any], before: list[dict[str, Any]]) -> None:
    """The tools act with the accounts of the administrator."""
    known = {item["name"]: tools_of(item) for item in before}
    for item in items:
        if isinstance(item, dict) and tools_of(item) != known.get(item.get("was") or item.get("name"), {}):
            raise ValueError("Only an administrator can choose the tools of a model.")


def edit_specialized(
    instance: InferenceInstance, change: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
) -> None:
    """Change the list that is stored at this moment. Same errors as ``change_specialized``."""
    if instance.launch_mode not in CHAT_MODES:
        raise ValueError("Only a model that chats can be specialized.")

    def changed(config: dict[str, Any]) -> dict[str, Any]:
        before = config.get("specialized") or []
        return {**config, "specialized": keep_protection(change(before), before, config.get("protection") or [])}

    _change_while_running(instance, changed)


def change_protection(instance: InferenceInstance, special: str, rule: str, *, is_on: bool) -> None:
    """Turn a protection rule on or off for a model, or for one of its specialized names.

    Raises:
        ValueError: unknown rule or name.
        InstanceSlotBusy: a start or stop is in progress.
        ProtectionError: the rules of the user cannot be read.
    """
    if is_on and is_own(rule) and rule not in protection_rules():
        raise ValueError("This rule is no longer there. Reload the page.")

    def changed(owner: dict[str, Any]) -> dict[str, Any]:
        others = [name for name in owner.get("protection") or [] if name != rule]
        return {**owner, "protection": checked_names([*others, rule] if is_on else others)}

    def change(config: dict[str, Any]) -> dict[str, Any]:
        checked_names([rule])
        if not special:
            return changed(config)
        items = config.get("specialized") or []
        if special not in [item["name"] for item in items]:
            raise ValueError("This specialized model is no longer there. Reload the page.")
        return {**config, "specialized": [changed(item) if item["name"] == special else item for item in items]}

    _change_while_running(instance, change)


def names_that_follow(rule: str) -> list[str]:
    """The names of the models that follow a protection rule."""
    return [name for instance in InferenceInstance.named().order_by("model_name", "port") for name in _followers(instance, rule)]


def _followers(instance: InferenceInstance, rule: str) -> list[str]:
    config = instance.server_config or {}
    owners = [(instance_gateway_alias(instance), config)]
    owners += [(item["name"], item) for item in config.get("specialized") or []]
    return [name for name, owner in owners if rule in (owner.get("protection") or [])]


def delete_rule(rule: str) -> None:
    """Delete a protection rule of the user, for every model that follows it.

    The models leave it first: a rule that is asked for and does not exist refuses the requests. Once more
    after, for a switch turned on in the meantime.

    Raises:
        ValueError, InstanceSlotBusy, ProtectionError: the rule is still there, but some models may have left it.
    """
    _leave(rule)
    forget_rule(rule)
    _leave(rule)


def _leave(rule: str) -> None:
    def without(owner: dict[str, Any]) -> dict[str, Any]:
        return {**owner, "protection": [name for name in owner.get("protection") or [] if name != rule]}

    def change(config: dict[str, Any]) -> dict[str, Any]:
        return {**without(config), "specialized": [without(item) for item in config.get("specialized") or []]}

    for instance in InferenceInstance.anywhere.all():
        if _followers(instance, rule):
            _change_while_running(instance, change)


def _change_while_running(
    instance: InferenceInstance, change: Callable[[dict[str, Any]], dict[str, Any]]
) -> None:
    with instance_slot_lock(instance.port, timeout_seconds=USER_ACTION_SLOT_WAIT_SECONDS):
        instance.refresh_from_db()
        config = change(dict(instance.server_config or {}))
        if not instance.mac_id:  # Its own Mac checks the settings of the others.
            config = validate_and_normalize_server_config(instance.launch_mode, config, instance.model_name)
            validate_instance_gateway_aliases(config, instance.model_name, exclude_instance_id=instance.pk)
        instance.server_config = config
        instance.save(update_fields=["server_config"])
        forget_former_names(instance.pk, config)
    clear_gateway_route_cache()
