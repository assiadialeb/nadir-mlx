"""Which model can take the place of another one, with which settings, and what changes (MLX-223)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from orchestrator.answer_defaults import CHAT_MODES
from orchestrator.gateway_aliases import instance_gateway_alias
from orchestrator.memory_pressure import load_transformer_shape
from orchestrator.model_utils import chat_template, get_model_capabilities, get_model_path, model_reads_images
from orchestrator.models import InferenceInstance, ModelReplacement
from orchestrator.native_mtp import folder_includes_mtp, needs_model_code
from orchestrator.reasoning_levels import reasoning_levels
from orchestrator.server_config_schema import get_config_fields_for_mode, validate_and_normalize_server_config
from orchestrator.server_manager import get_downloaded_models
from orchestrator.ui_selectors import main_mode

# They belong to the names, or to the way this Mac runs them.
_KEPT = ("host", "gateway_aliases", "specialized", "protection", "ops", "summarize", "max_concurrent_upstream")
# Kept when the new model has them too.
_VOICE = ("voice_id", "lang_code", "speaking_rate", "language")
_ENGINES = {"TEXT": "mlx-lm", "MULTIMODAL": "mlx-vlm"}
_NAMES = ("host", "model_id", "gateway_aliases")


@dataclass(frozen=True)
class Choice:
    """A real model, and the settings that it runs with."""

    model: str
    mode: str
    config: dict[str, Any]


def _kind(mode: str) -> str:
    return "CHAT" if mode in CHAT_MODES else mode


def _mode_of(model: str, kind: str) -> str | None:
    """How this model runs for this kind of work. Some models can do several kinds."""
    can_do = {
        name: True for name, is_able in get_model_capabilities(model).items()
        if is_able and _kind(main_mode({name: True})) == kind
    }
    return main_mode(can_do) if can_do else None


def possible_models(instance: InferenceInstance) -> list[str]:
    """The downloaded models of the same kind."""
    kind = _kind(instance.launch_mode)
    return [name for name in get_downloaded_models() if name != instance.model_name and _mode_of(name, kind)]


def choose(instance: InferenceInstance, model: str) -> Choice:
    """Raises: ValueError, with a message for the user."""
    if model not in possible_models(instance):
        raise ValueError("Choose a downloaded model of the same kind.")
    mode = _mode_of(model, _kind(instance.launch_mode))
    present = instance.server_config or {}
    fields = {field.name: field for field in get_config_fields_for_mode(mode, model)}
    voice = {
        name: present[name] for name in _VOICE
        if name in present and name in fields and _has(fields[name].choices, present[name])
    }
    return _with_names(instance, model, mode, voice)


def go_back(instance: InferenceInstance, change: ModelReplacement) -> Choice:
    """The former model with its own settings, and the names of today.

    Raises:
        ValueError: its files are gone.
    """
    if change.former_model not in get_downloaded_models():
        raise ValueError(f"The files of {change.former_model} are no longer there.")
    return _with_names(instance, change.former_model, change.former_mode, change.former_config)


def former_model(change: ModelReplacement) -> Choice:
    return Choice(change.former_model, change.former_mode, change.former_config)


def _has(choices: tuple[tuple[str, str], ...], value: Any) -> bool:
    return not choices or value in [choice for choice, _label in choices]


def _with_names(instance: InferenceInstance, model: str, mode: str, own: dict[str, Any]) -> Choice:
    present = instance.server_config or {}
    config = {name: value for name, value in own.items() if name not in _KEPT}
    config |= {name: present[name] for name in _KEPT if name in present}
    config["model_id"] = instance_gateway_alias(instance)
    return Choice(model, mode, validate_and_normalize_server_config(mode, config, model))


# --- What to tell before the change ---


def differences(instance: InferenceInstance, choice: Choice) -> list[dict[str, Any]]:
    """What the two models can do, then the settings that are not the same."""
    before = _facts(Choice(instance.model_name, instance.launch_mode, instance.server_config or {}))
    after = _facts(choice)
    rows = [
        {"label": label, "before": _word(before.get(label)), "after": _word(value),
         "is_lost": before.get(label) is True and value is False}
        for label, value in after.items()
    ]
    return rows + _changed_settings(instance, choice)


def _facts(choice: Choice) -> dict[str, Any]:
    if choice.mode not in CHAT_MODES:
        return {}
    shape = load_transformer_shape(choice.model)
    template = chat_template(str(get_model_path(choice.model)))
    longest = shape.max_position_embeddings if shape else None
    return {
        "Engine": _ENGINES[choice.mode],
        "Longest conversation": f"{longest:,} tokens" if longest else None,
        "Reads images": choice.mode == "MULTIMODAL" and model_reads_images(choice.model),
        "Uses tools": "tools" in template if template else None,
        "Can think before it answers": bool(reasoning_levels(choice.model)) or "think" in template if template else None,
        "Fast generation (MTP)": _is_fast(choice),
    }


def _is_fast(choice: Choice) -> bool:
    advanced = choice.config.get("advanced") or {}
    return bool(advanced.get("draft_model")) or advanced.get("draft_kind") == "mtp" and folder_includes_mtp(choice.model)


def _word(value: Any) -> str:
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return "—" if value in (None, "") else str(value)


def _changed_settings(instance: InferenceInstance, choice: Choice) -> list[dict[str, Any]]:
    before, after = _settings(instance.server_config or {}), _settings(choice.config)
    labels = {
        field.name: field.label
        for field in [*get_config_fields_for_mode(instance.launch_mode), *get_config_fields_for_mode(choice.mode)]
    }
    return [
        {"label": labels.get(name, name), "before": _word(before.get(name)), "after": _word(after.get(name)), "is_lost": False}
        for name in sorted(before.keys() | after.keys())
        if before.get(name) != after.get(name)
    ]


def _settings(config: dict[str, Any]) -> dict[str, Any]:
    left_out = {*_NAMES, *_KEPT, "registry", "advanced"}
    return {name: value for name, value in config.items() if name not in left_out} | (config.get("advanced") or {})


def warnings(instance: InferenceInstance, choice: Choice) -> list[str]:
    """What the user must know before the change."""
    present, told = instance.server_config or {}, []
    if choice.mode == "EMBEDDING":
        told.append(
            "The documents that your apps have already indexed must be indexed again: two models never give the same numbers."
        )
    voice = present.get("voice_id")
    if choice.mode == "TTS" and voice and choice.config.get("voice_id") != voice:
        told.append(f"The new model does not have the voice “{voice}”. It uses “{choice.config.get('voice_id') or 'its own one'}”.")
    if choice.mode in CHAT_MODES:
        levels = reasoning_levels(choice.model) or ("off", "on")
        lost = [item["name"] for item in present.get("specialized") or [] if item.get("reasoning") and item["reasoning"] not in levels]
        if lost:
            told.append(f"The new model does not have the same levels of reasoning. Check these specialized models after the change: {', '.join(lost)}.")
        if needs_model_code(choice.model):
            told.append("The new model needs its own Python code. After the change, allow it in the options, only if you trust its author.")
    return told
