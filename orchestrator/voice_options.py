"""Voices and options of a voice or transcription model, by family (MLX-196)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from orchestrator import more_voices
from orchestrator import qwen3_tts_voices as qwen3
from orchestrator.audio_models import (
    CHATTERBOX,
    KOKORO,
    ORPHEUS,
    OTHER,
    QWEN3_TTS,
    VOXTRAL,
    is_voice_described,
    read_audio_model,
)
from orchestrator.kokoro_voices import KOKORO_VOICES
from orchestrator.model_utils import resolve_model_dir, validated_optional_model_filesystem_ref
from orchestrator.personal_voices import VOICES_PATH, checked_voices

if TYPE_CHECKING:
    from orchestrator.models import InferenceInstance
    from orchestrator.server_config_schema import ConfigFieldSpec

# Options that a family does not have.
_UNUSED_FIELDS = {
    QWEN3_TTS: {"speaking_rate"},
    ORPHEUS: {"speaking_rate", "lang_code"},
    CHATTERBOX: {"speaking_rate"},
    VOXTRAL: {"language", "chunk_duration"},
    OTHER: {"voice_id", "speaking_rate", "lang_code", "language", "chunk_duration"},
}

_VOICE_HELP = {
    ORPHEUS: "When the app does not say. These voices speak English only.",
    CHATTERBOX: "When the app does not say.",
    QWEN3_TTS: "When the app does not say. No voice of this model is French: Kokoro has one.",
}
_LANGUAGE_HELP = "The language of the texts, when the app does not say. It is read better when it is chosen here."


def family_of(model_name: str | None, launch_mode: str) -> str:
    """The family of an installed model. Empty when its files do not give one of this kind."""
    try:
        model = read_audio_model(resolve_model_dir(model_name or ""))
    except ValueError:
        return ""
    return model.family if model and model.mode == launch_mode else ""


def personal_voices(model_name: str, config: dict[str, Any] | None) -> dict[str, Path]:
    """The voices that the settings of the model add, by name.

    Raises:
        ValueError: when the folder has none, with a message for the user.
    """
    folder = validated_optional_model_filesystem_ref(((config or {}).get("advanced") or {}).get(VOICES_PATH))
    return checked_voices(folder, resolve_model_dir(model_name)) if folder else {}


def added_voices(model_name: str, config: dict[str, Any] | None) -> tuple[str, ...]:
    """The names of ``personal_voices``. Empty when they cannot be read: the start of the model says why."""
    try:
        return tuple(personal_voices(model_name, config))
    except ValueError:
        return ()


def own_voices(model_name: str, added: tuple[str, ...] = ()) -> qwen3.Choices | None:
    """The voices of a model that does not have those of Kokoro."""
    family = family_of(model_name, "TTS")
    if family in ("", KOKORO):
        return None
    return more_voices.voices_of(family, resolve_model_dir(model_name), added)


def voices_beside_kokoro(instance: InferenceInstance) -> tuple[str, ...]:
    """The voices that the user added to Kokoro, on this Mac."""
    if instance.mac_id or instance.launch_mode != "TTS" or family_of(instance.model_name, "TTS") != KOKORO:
        return ()
    return added_voices(instance.model_name, instance.server_config)


def is_described(model_name: str) -> bool:
    """The user describes the voice of this model, in place of a choice in a list."""
    try:
        return is_voice_described(resolve_model_dir(model_name))
    except ValueError:
        return False


def voices_of(instance: InferenceInstance) -> qwen3.Choices | None:
    """``own_voices``, on every Mac."""
    if not instance.mac_id:
        return own_voices(instance.model_name, added_voices(instance.model_name, instance.server_config))
    voices = instance.facts.get("voices")
    return None if voices is None else tuple((value, label) for value, label in voices)


def has_described_voice(instance: InferenceInstance) -> bool:
    return bool(instance.facts.get("is_described")) if instance.mac_id else is_described(instance.model_name)


def fields_of_family(
    fields: list[ConfigFieldSpec], launch_mode: str, model_name: str | None, added: tuple[str, ...] = ()
) -> list[ConfigFieldSpec]:
    """The options that this model has, with its own voices and languages. ``added``: the voices of the user."""
    if launch_mode not in ("TTS", "STT"):
        return fields
    family = family_of(model_name, launch_mode)
    unused = "voice_id" if is_described(model_name or "") else "voice_description"
    kept = [field for field in fields if field.name != unused and field.name not in _UNUSED_FIELDS.get(family, ())]
    own = _own_choices(family, model_name or "", added)
    return [replace(field, **own.get(field.name, {})) for field in kept if own.get(field.name) != {}]


def _own_choices(family: str, model_name: str, added: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """What changes in the options of this family. Nothing in place of a field: the model does not have it."""
    if family == KOKORO:
        return {"voice_id": {"choices": (*((name, name) for name in added), *KOKORO_VOICES)}} if added else {}
    if family not in _VOICE_HELP:
        return {}
    folder = resolve_model_dir(model_name)
    voices = more_voices.voices_of(family, folder, added)
    voice = {
        "choices": voices, "default": qwen3.choose_voice(None, voices[0][0], voices), "help_text": _VOICE_HELP[family],
    } if voices else {}
    if family == QWEN3_TTS:
        # Aiden first, when the model has him.
        voice = voice and voice | {"default": qwen3.choose_voice(None, None, voices)}
        languages, default = qwen3.languages_of(folder), qwen3.DEFAULT_LANGUAGE
    else:
        languages, default = more_voices.languages_of(folder), "fr"
    language = {"choices": languages, "default": default, "help_text": _LANGUAGE_HELP} if languages else {}
    return {"voice_id": voice, "lang_code": language}
