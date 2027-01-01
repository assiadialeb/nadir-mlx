"""Specialized models of a server, managed by an assistant (MLX-198).

Only the user reads the instructions, in the app: nothing here returns them.
"""

from __future__ import annotations

from typing import Any

from orchestrator.instance_changes import edit_specialized
from orchestrator.mcp.options import SWITCHED_OFF, can_change_options
from orchestrator.models import InferenceInstance
from orchestrator.reasoning_levels import reasoning_choices
from orchestrator.specialized_models import SpecializedModel, find_specialized, specialized_models

_CAN_BE_EMPTY = ("instructions", "temperature", "max_tokens", "reasoning", "source_language", "target_language")


def list_specialized(instance: InferenceInstance) -> dict[str, Any]:
    return {
        "instance_id": instance.pk,
        "model_name": instance.model_name,
        "changes_allowed": can_change_options(),
        "reasoning_choices": list(reasoning_choices(instance)),
        "specialized_models": [
            {
                "name": special.name,
                "skills": list(special.skills),
                "has_instructions": bool(special.system_prompt),
                "temperature": special.temperature,
                "max_tokens": special.max_tokens,
                "reasoning": special.reasoning or None,
                **_languages(special),
            }
            for special in specialized_models(instance.server_config)
        ],
    }


def _languages(special: SpecializedModel) -> dict[str, str]:
    """Only for a model made to translate."""
    languages = {"source_language": special.source_language, "target_language": special.target_language}
    return {name: code for name, code in languages.items() if code}


def set_specialized(
    instance: InferenceInstance, name: str, given: dict[str, Any], *, empty: list[str] | None = None
) -> dict[str, Any]:
    """Create a specialized model, or change what is given of an existing one.

    Raises:
        ValueError: refused change. Nothing was changed.
        InstanceSlotBusy: a start or stop is in progress.
    """
    _check_allowed()
    unknown = set(empty or []) - set(_CAN_BE_EMPTY)
    if unknown:
        raise ValueError(f"{min(unknown)}: cannot be emptied. Choose from {', '.join(_CAN_BE_EMPTY)}.")
    reasoning = given.get("reasoning")
    if reasoning and reasoning not in reasoning_choices(instance):
        raise ValueError(f"reasoning: choose from {', '.join(reasoning_choices(instance))}.")
    changes = {_stored(key): value for key, value in given.items() if value is not None}
    changes |= {_stored(key): None for key in empty or []}

    def change(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        known = find_specialized({"specialized": items}, name)
        if known is None:
            return [*items, {"name": name, **changes}]
        return [{**item, **changes} if item["name"] == known.name else item for item in items]

    edit_specialized(instance, change)
    return list_specialized(instance)


def remove_specialized(instance: InferenceInstance, name: str) -> dict[str, Any]:
    """Remove a specialized model. The model itself stays.

    Raises:
        ValueError: not allowed, or no such name.
        InstanceSlotBusy: a start or stop is in progress.
    """
    _check_allowed()

    def change(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        known = find_specialized({"specialized": items}, name)
        if known is None:
            raise ValueError(f"This server has no specialized model named '{name[:80]}'.")
        return [item for item in items if item["name"] != known.name]

    edit_specialized(instance, change)
    return list_specialized(instance)


def _stored(key: str) -> str:
    return "system_prompt" if key == "instructions" else key


def _check_allowed() -> None:
    if not can_change_options():
        raise ValueError(SWITCHED_OFF)
