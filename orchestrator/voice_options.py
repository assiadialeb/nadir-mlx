"""Voices and options of a voice or transcription model, by family (MLX-196)."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from orchestrator import qwen3_tts_voices as qwen3
from orchestrator.audio_models import KOKORO, OTHER, QWEN3_TTS, VOXTRAL, is_voice_described, read_audio_model
from orchestrator.model_utils import resolve_model_dir

if TYPE_CHECKING:
    from orchestrator.models import InferenceInstance
    from orchestrator.server_config_schema import ConfigFieldSpec

# Options that a family does not have.
_UNUSED_FIELDS = {
    QWEN3_TTS: {"speaking_rate"},
    VOXTRAL: {"language", "chunk_duration"},
    OTHER: {"voice_id", "speaking_rate", "lang_code", "language", "chunk_duration"},
}


def family_of(model_name: str | None, launch_mode: str) -> str:
    """The family of an installed model. Empty when its files do not give one of this kind."""
    try:
        model = read_audio_model(resolve_model_dir(model_name or ""))
    except ValueError:
        return ""
    return model.family if model and model.mode == launch_mode else ""


def own_voices(model_name: str) -> qwen3.Choices | None:
    """The voices of a model that does not have those of Kokoro."""
    family = family_of(model_name, "TTS")
    if family in ("", KOKORO):
        return None
    return qwen3.voices_of(resolve_model_dir(model_name)) if family == QWEN3_TTS else ()


def is_described(model_name: str) -> bool:
    """The user describes the voice of this model, in place of a choice in a list."""
    try:
        return is_voice_described(resolve_model_dir(model_name))
    except ValueError:
        return False


def voices_of(instance: InferenceInstance) -> qwen3.Choices | None:
    """``own_voices``, on every Mac."""
    if not instance.mac_id:
        return own_voices(instance.model_name)
    voices = instance.facts.get("voices")
    return None if voices is None else tuple((value, label) for value, label in voices)


def has_described_voice(instance: InferenceInstance) -> bool:
    return bool(instance.facts.get("is_described")) if instance.mac_id else is_described(instance.model_name)


def fields_of_family(
    fields: list[ConfigFieldSpec], launch_mode: str, model_name: str | None
) -> list[ConfigFieldSpec]:
    """The options that this model has, with its own voices and languages."""
    if launch_mode not in ("TTS", "STT"):
        return fields
    family = family_of(model_name, launch_mode)
    unused = "voice_id" if is_described(model_name or "") else "voice_description"
    kept = [field for field in fields if field.name != unused and field.name not in _UNUSED_FIELDS.get(family, ())]
    if family != QWEN3_TTS:
        return kept
    folder = resolve_model_dir(model_name or "")
    voices, languages = qwen3.voices_of(folder), qwen3.languages_of(folder)
    own = {
        "voice_id": {
            "choices": voices,
            "default": qwen3.choose_voice(None, None, voices),
            "help_text": "When the app does not say. No voice of this model is French: Kokoro has one.",
        },
        "lang_code": {
            "choices": languages,
            "default": qwen3.choose_language(None, None, languages),
            "help_text": "The language of the texts. It is read better when it is chosen here.",
        },
    }
    return [replace(field, **own.get(field.name, {})) for field in kept]
