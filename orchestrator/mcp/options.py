"""Options of a model server, read and changed by an assistant (MLX-166)."""

from __future__ import annotations

import copy
import json
from typing import Any

from django.utils import timezone

from mlx_orchestrator.user_settings import SETTINGS_LOCK, settings_file, write_settings_file
from orchestrator.answer_defaults import CHAT_MODES, values_in_use
from orchestrator.env_utils import env_bool
from orchestrator.instance_changes import change_options
from orchestrator.models import InferenceInstance
from orchestrator.mtp_draft_validation import resolve_draft_model_directory
from orchestrator.reasoning_levels import reasoning_levels
from orchestrator.server_config_schema import (
    ADVANCED_FIELD_SPECS,
    OPS_FIELD_NAMES,
    ConfigFieldSpec,
    advanced_whitelist_for_mode,
    build_default_server_config,
    get_fields_for_mode,
    read_enable_thinking_from_server_config,
    validate_and_normalize_server_config,
)

CAN_CHANGE_ENV = "NADIR_MCP_CAN_CHANGE_OPTIONS"
SWITCHED_OFF = (
    "Changing options is turned off. The user can allow it in Nadir: "
    "Settings > Advanced > Let it change their options, then restart."
)
# Changed by the user only, in the app.
_READ_ONLY = {
    "host": "it can open the model to the network",
    "trust_remote_code": "it runs code downloaded with the model",
    "adapter_path": "it reads files outside the models folder",
    "loras": "the user chooses the files that change the images",
    "voices_path": "the user chooses the voices that can be copied",
    "model_id": "the apps of the user use this name",
    "gateway_aliases": "the apps of the user use these names",
}
_ADVANCED_HELP = {
    "chat_template_args": "Values for the chat template of the model.",
    "decode_concurrency": "Answers written at the same time.",
    "draft_kind": "How the draft model speeds up the answers.",
    "draft_model": "Small downloaded model that speeds up the answers: the name of its folder. "
        "A Qwen4 model whose name ends with -mtp uses its own folder.",
    "kv_bits": "Compresses the memory of the conversation.",
    "min_p": "Sampling, when the app does not say.",
    "prefill_step_size": "Tokens of the question read at each step.",
    "prompt_cache_bytes": "Most memory for the questions already read, in bytes.",
    "prompt_cache_size": "Number of conversations kept to answer faster.",
    "prompt_concurrency": "Questions read at the same time.",
    "thinking_budget": "Most tokens for the reasoning.",
}
_WIDGET_TYPES = {"checkbox": "bool", "number": "number", "select": "enum"}
_HISTORY_FILE = "mcp-previous-options.json"
_HISTORY_LENGTH = 20


def can_change_options() -> bool:
    return env_bool(CAN_CHANGE_ENV, False)


def _read_value(launch_mode: str, config: dict[str, Any], name: str) -> Any:
    if name == "enable_thinking":
        return read_enable_thinking_from_server_config(launch_mode, config)
    if name in OPS_FIELD_NAMES:
        return (config.get("ops") or {}).get(name)
    if name in advanced_whitelist_for_mode(launch_mode):
        return (config.get("advanced") or {}).get(name)
    return config.get(name)


def _field_row(field: ConfigFieldSpec) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": field.name,
        "label": field.label,
        "help": field.help_text,
        "type": _WIDGET_TYPES.get(field.widget, "string"),
    }
    if field.choices:
        row["choices"] = [value for value, _label in field.choices]
    return {**row, **_limits(field)}


def _advanced_row(name: str) -> dict[str, Any]:
    spec = ADVANCED_FIELD_SPECS.get(name)
    row: dict[str, Any] = {"name": name, "label": name, "help": _ADVANCED_HELP.get(name, "")}
    if spec is None:
        return {**row, "type": "string"}
    row["type"] = spec.value_type
    if spec.choices:
        row["choices"] = sorted(spec.choices)
    return {**row, **_limits(spec)}


def _limits(spec: Any) -> dict[str, Any]:
    limits = {"min": spec.min_value, "max": spec.max_value}
    return {key: value for key, value in limits.items() if value is not None}


def _option_rows(launch_mode: str, model_name: str) -> list[dict[str, Any]]:
    # A model that always thinks has levels, the others have a switch.
    unused = "enable_thinking" if reasoning_levels(model_name) else "reasoning_effort"
    fields = [field for field in get_fields_for_mode(launch_mode, model_name) if field.name != unused]
    names = {field.name for field in fields} | {unused}
    advanced = sorted(advanced_whitelist_for_mode(launch_mode) - names)
    return [_field_row(field) for field in fields] + [_advanced_row(name) for name in advanced]


def option_values(instance: InferenceInstance) -> dict[str, Any]:
    """Options that have a value, by name."""
    values = {
        row["name"]: _read_value(instance.launch_mode, instance.server_config or {}, row["name"])
        for row in _option_rows(instance.launch_mode, instance.model_name)
    }
    return {name: value for name, value in values.items() if value is not None}


def describe_options(instance: InferenceInstance) -> dict[str, Any]:
    """Every option of the server: value, default, allowed values, and whether it can change."""
    mode = instance.launch_mode
    defaults = build_default_server_config(mode, instance.model_name)
    options = []
    used = values_in_use(instance.model_name, instance.server_config) if mode in CHAT_MODES else {}
    for row in _option_rows(mode, instance.model_name):
        name = row["name"]
        row["value"] = _read_value(mode, instance.server_config or {}, name)
        row["default"] = _read_value(mode, defaults, name)
        if name in used:
            row["in_use"], row["chosen_by"] = used[name]["value"], used[name]["source"]
        if name in _READ_ONLY:
            row["changed_in_the_app_only"] = _READ_ONLY[name]
        options.append(row)
    return {
        "instance_id": instance.pk,
        "model_name": instance.model_name,
        "launch_mode": mode,
        "status": instance.status,
        "changes_allowed": can_change_options(),
        "changes_that_can_be_undone": len(_history(instance.pk)),
        "options": options,
    }


def _check_value(row: dict[str, Any], value: Any) -> None:
    """What the form of the app cannot send, but an assistant can."""
    name = row["name"]
    if value is None:
        return
    if row["type"] == "bool" and not isinstance(value, bool):
        raise ValueError(f"{name}: must be true or false.")
    if row["type"] in ("number", "int", "float") and (
        isinstance(value, bool) or not isinstance(value, (int, float))
    ):
        raise ValueError(f"{name}: must be a number.")
    if row["type"] in ("string", "enum") and not isinstance(value, (str, int)):
        raise ValueError(f"{name}: must be a text.")
    if name == "draft_model" and resolve_draft_model_directory(str(value)) is None:
        raise ValueError("draft_model: must be the folder of a downloaded model.")


def _check_changes(instance: InferenceInstance, changes: dict[str, Any]) -> None:
    launch_mode = instance.launch_mode
    rows = {row["name"]: row for row in _option_rows(launch_mode, instance.model_name)}
    if not changes:
        raise ValueError("Give at least one option to change.")
    for name, value in changes.items():
        if name not in rows:
            raise ValueError(f"{name}: unknown option for a {launch_mode} model.")
        if name in _READ_ONLY:
            raise ValueError(f"{name}: only the user can change it, in the app: {_READ_ONLY[name]}.")
        _check_value(rows[name], value)


def _changed_config(instance: InferenceInstance, changes: dict[str, Any]) -> dict[str, Any]:
    """The stored options with the changes. ``None`` goes back to the default."""
    mode = instance.launch_mode
    config = copy.deepcopy(instance.server_config or {})
    config.pop("enable_thinking", None)  # Left by former versions, always at its default.
    advanced_names = advanced_whitelist_for_mode(mode)
    for name, value in changes.items():
        if name == "enable_thinking":
            config[name] = bool(value)
            continue
        target = config
        if name in OPS_FIELD_NAMES:
            target = config.setdefault("ops", {})
        elif name in advanced_names:
            target = config.setdefault("advanced", {})
        if value is None:
            target.pop(name, None)
        else:
            target[name] = value
    return validate_and_normalize_server_config(mode, config, instance.model_name)


def _apply(instance: InferenceInstance, changes: dict[str, Any], *, restart: bool) -> dict[str, Any]:
    """Save the options and return the former values of those that changed."""
    before = option_values(instance)
    # Checked before the server stops: a refused value changes nothing.
    config = _changed_config(instance, changes)
    if instance.status in ("RUNNING", "LOADING") and not restart:
        raise ValueError(
            "The model is running. Call again with restart=true: it stops the requests in "
            "progress and loads the model again. Or stop it first."
        )
    change_options(instance, port=None, launch_mode=None, server_config=config, restart=restart)
    instance.refresh_from_db()
    after = option_values(instance)
    return {name: before.get(name) for name in {*before, *after} if before.get(name) != after.get(name)}


def set_options(instance: InferenceInstance, changes: dict[str, Any], *, restart: bool) -> dict[str, Any]:
    """Change some options; the others keep their value.

    Raises:
        ValueError: refused change. Nothing was changed.
        InstanceSlotBusy: a start or stop is in progress.
    """
    if not can_change_options():
        raise ValueError(SWITCHED_OFF)
    _check_changes(instance, changes)
    previous = _apply(instance, changes, restart=restart)
    if previous:
        _save_history(instance.pk, [*_history(instance.pk), {
            "changed_at": timezone.now().isoformat(), "previous": previous,
        }])
    return _answer(instance, previous, restart=restart)


def undo_options(instance: InferenceInstance, *, steps: int, restart: bool) -> dict[str, Any]:
    """Give back their former value to the options of the last changes.

    Raises:
        ValueError: nothing to undo, or a running server without ``restart``.
        InstanceSlotBusy: a start or stop is in progress.
    """
    if not can_change_options():
        raise ValueError(SWITCHED_OFF)
    history = _history(instance.pk)
    if not 1 <= steps <= len(history):
        raise ValueError(f"{len(history)} change(s) can be undone for this server.")
    changes: dict[str, Any] = {}
    # The oldest of these changes has the values to go back to.
    for entry in reversed(history[-steps:]):
        changes.update(entry["previous"])
    previous = _apply(instance, changes, restart=restart)
    _save_history(instance.pk, history[:-steps])
    return _answer(instance, previous, restart=restart)


def _answer(
    instance: InferenceInstance, previous: dict[str, Any], *, restart: bool
) -> dict[str, Any]:
    values = option_values(instance)
    return {
        "instance_id": instance.pk,
        # The start goes on in the background: the stored status is still the one of the stop.
        "status": "LOADING" if restart else instance.status,
        "changed": {
            name: {"from": value, "to": values.get(name)} for name, value in sorted(previous.items())
        },
        "changes_that_can_be_undone": len(_history(instance.pk)),
    }


def _read_history_file() -> dict[str, list[dict[str, Any]]]:
    try:
        data = json.loads(settings_file().with_name(_HISTORY_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _history(instance_id: int) -> list[dict[str, Any]]:
    return _read_history_file().get(str(instance_id), [])


def _save_history(instance_id: int, entries: list[dict[str, Any]]) -> None:
    with SETTINGS_LOCK:
        data = {**_read_history_file(), str(instance_id): entries[-_HISTORY_LENGTH:]}
        known = {str(pk) for pk in InferenceInstance.objects.values_list("pk", flat=True)}
        kept = {pk: rows for pk, rows in data.items() if rows and pk in known}
        write_settings_file(kept, settings_file().with_name(_HISTORY_FILE))
