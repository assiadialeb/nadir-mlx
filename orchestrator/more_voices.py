"""Voices and languages of Orpheus and Chatterbox (MLX-314)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from orchestrator import qwen3_tts_voices as qwen3
from orchestrator.audio_models import CHATTERBOX, ORPHEUS, QWEN3_TTS, needs_recording, read_config
from orchestrator.kokoro_tts_utils import LANG_ALIASES
from orchestrator.personal_voices import OWN_VOICE
from orchestrator.qwen3_tts_voices import Choices

ORPHEUS_MAN = "leo"
# The voices of the English version, the most natural first.
ORPHEUS_VOICES: Choices = (
    ("tara", "Tara (woman)"), ("leah", "Leah (woman)"), ("jess", "Jess (woman)"), ("leo", "Leo (man)"),
    ("dan", "Dan (man)"), ("mia", "Mia (woman)"), ("zac", "Zac (man)"), ("zoe", "Zoe (woman)"),
)
_LANGUAGES: Choices = (
    ("ar", "Arabic"), ("zh", "Chinese"), ("da", "Danish"), ("nl", "Dutch"), ("en", "English"), ("fi", "Finnish"),
    ("fr", "French"), ("de", "German"), ("el", "Greek"), ("he", "Hebrew"), ("hi", "Hindi"), ("it", "Italian"),
    ("ja", "Japanese"), ("ko", "Korean"), ("ms", "Malay"), ("no", "Norwegian"), ("pl", "Polish"),
    ("pt", "Portuguese"), ("ru", "Russian"), ("es", "Spanish"), ("sw", "Swahili"), ("sv", "Swedish"), ("tr", "Turkish"),
)
# The letters that Kokoro uses.
_FROM_KOKORO = {"a": "en", "b": "en", "e": "es", "f": "fr", "h": "hi", "i": "it", "j": "ja", "p": "pt", "z": "zh"}


def voices_of(family: str, model_path: Path, added: Iterable[str] = ()) -> Choices:
    """The voices of a model that does not have those of Kokoro, then those that the user added."""
    voices: Choices = ()
    if family == ORPHEUS:
        voices = ORPHEUS_VOICES
    if family == QWEN3_TTS:
        voices = qwen3.voices_of(model_path)
    added = tuple((name, name) for name in added)
    if family == CHATTERBOX and added and not needs_recording(model_path):
        voices = ((OWN_VOICE, "The one of the model"),)
    return voices + added


def languages_of(model_path: Path) -> Choices:
    """The languages of a Chatterbox model. Empty when it only speaks English."""
    return _LANGUAGES if read_config(model_path).get("multilingual") else ()


def choose_language(requested: str | None, default: str | None) -> str:
    """The code of a language, from its code, its name, or the letter of Kokoro. The default one when it is not known."""
    codes = {**{name.lower(): code for code, name in _LANGUAGES}, **{code: code for code, _name in _LANGUAGES}}
    for wanted in (requested, default):
        word = (wanted or "").strip().lower().replace("_", "-")
        letter = LANG_ALIASES.get(word) or LANG_ALIASES.get(word.split("-")[0]) or ""
        if code := codes.get(word) or codes.get(word.split("-")[0]) or _FROM_KOKORO.get(letter):
            return code
    return "fr"
