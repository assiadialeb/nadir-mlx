"""Voices and languages of Qwen3-TTS, read from the files of the model (MLX-196)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from orchestrator.audio_models import read_config
from orchestrator.kokoro_tts_utils import LANG_ALIASES, OPENAI_MALE_VOICES, OPENAI_TTS_VOICES

Choices = tuple[tuple[str, str], ...]

# No voice of this model is French. Of those tried by ear in French, Aiden and Sohee are correct, Vivian is not.
DEFAULT_VOICE = "aiden"
DEFAULT_LANGUAGE = "french"
_DEFAULT_MAN = "aiden"
# Voices of the official models. All of them speak every language of the model.
_WOMEN = frozenset({"serena", "vivian", "ono_anna", "sohee"})
_MEN = frozenset({"uncle_fu", "ryan", "aiden", "eric", "dylan"})
# Names of languages, by the letters that Kokoro uses.
_KOKORO_LANGUAGES = {
    "a": "english", "b": "english", "e": "spanish", "f": "french",
    "i": "italian", "j": "japanese", "p": "portuguese", "z": "chinese",
}
_MORE_LANGUAGES = {"de": "german", "ko": "korean", "ru": "russian"}


def _talker(model_path: Path) -> dict[str, Any]:
    talker = read_config(model_path).get("talker_config")
    return talker if isinstance(talker, dict) else {}


def _voice_label(voice: str) -> str:
    name = voice.replace("_", " ").title()
    if voice in _WOMEN:
        return f"{name} (woman)"
    return f"{name} (man)" if voice in _MEN else name


def voices_of(model_path: Path) -> Choices:
    return tuple((voice, _voice_label(voice)) for voice in _talker(model_path).get("spk_id") or {})


def languages_of(model_path: Path) -> Choices:
    names = [name for name in _talker(model_path).get("codec_language_id") or {} if "dialect" not in name]
    return (("auto", "Found from the text"), *((name, name.capitalize()) for name in sorted(names)))


def choose_voice(requested: str | None, default: str | None, voices: Choices, man: str = _DEFAULT_MAN) -> str:
    """The voice of the model for a request.

    Raises:
        ValueError: with a message for the app.
    """
    # The voices that the user adds can have capital letters.
    names = {voice.lower(): voice for voice, _label in voices}
    wanted = (requested or "").strip().lower()
    if wanted in names:
        return names[wanted]
    if wanted in OPENAI_MALE_VOICES and man in names:
        return man
    if wanted and wanted not in OPENAI_TTS_VOICES:
        raise ValueError(f"Unknown voice '{requested}'. Voices of this model: {', '.join(names.values())}.")
    wanted = (default or "").lower()
    return next((names[voice] for voice in (wanted, DEFAULT_VOICE, *names) if voice in names), DEFAULT_VOICE)


def choose_language(requested: str | None, default: str | None, languages: Choices) -> str:
    """The language as the model names it. The default one when the model does not know it."""
    names = [name for name, _label in languages]
    wanted = (requested or "").strip().lower().replace("_", "-")
    main = wanted.split("-")[0]
    name = (
        _KOKORO_LANGUAGES.get(LANG_ALIASES.get(wanted) or LANG_ALIASES.get(main) or "")
        or _MORE_LANGUAGES.get(main)
        or wanted
    )
    return next((choice for choice in (name, default) if choice in names), DEFAULT_LANGUAGE)
