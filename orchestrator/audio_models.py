"""What an audio model is, read from its files: a voice or a transcription, and its family (MLX-196)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from orchestrator.model_utils import CONFIG_JSON

AudioMode = Literal["TTS", "STT"]

KOKORO = "kokoro"
QWEN3_TTS = "qwen3_tts"
WHISPER = "whisper"
PARAKEET = "parakeet"
QWEN3_ASR = "qwen3_asr"
VOXTRAL = "voxtral_realtime"
# Known by the engine, but never tried with Nadir: they only get the text, or the sound.
OTHER = "other"

# Families that Nadir knows by itself, by the type written in their files.
_KNOWN: dict[str, tuple[AudioMode, str]] = {
    "kokoro": ("TTS", KOKORO),
    "qwen3_tts": ("TTS", QWEN3_TTS),
    "chatterbox": ("TTS", OTHER),
    "chatterbox_turbo": ("TTS", OTHER),
    "whisper": ("STT", WHISPER),
    "parakeet": ("STT", PARAKEET),
    "parakeet_tdt": ("STT", PARAKEET),
    "qwen3_asr": ("STT", QWEN3_ASR),
    "voxtral_realtime": ("STT", VOXTRAL),
}
# The first ones that Nadir served. Some of their files do not say what they are.
_FIRST_FAMILIES: tuple[tuple[str, AudioMode], ...] = ((KOKORO, "TTS"), (PARAKEET, "STT"), (WHISPER, "STT"))
_PARAKEET_CLASSES = ("EncDecRNNTBPEModel", "EncDecHybridRNNTCTCBPEModel", "EncDecCTCModelBPE")
_ENGINE_MODES: dict[str, AudioMode] = {"tts": "TTS", "stt": "STT"}

# What the options of the model say of its voice, for the voice server.
VOICE_DESCRIPTION_ENV = "NADIR_VOICE_DESCRIPTION"
LONGEST_DESCRIPTION = 1000
# The version of Qwen3-TTS named VoiceDesign.
_DESCRIBED = "voice_design"
_NEEDS_RECORDING = (
    "This voice model has no voice of its own: it copies the one of a recording, "
    "which Nadir does not do. Choose Kokoro, or Qwen3-TTS CustomVoice or VoiceDesign."
)
_NEEDS_CODE = (
    "This model needs to run the code that comes with it. "
    "Nadir never does that for a voice or transcription model."
)


@dataclass(frozen=True)
class AudioModel:
    mode: AudioMode
    family: str
    # The name that the engine gives to the family.
    engine_type: str


def read_config(model_path: Path) -> dict[str, Any]:
    """The ``config.json`` of a model, or nothing when it cannot be read."""
    try:
        config = json.loads((model_path / CONFIG_JSON).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return config if isinstance(config, dict) else {}


def _first_family(words: str) -> AudioModel | None:
    for family, mode in _FIRST_FAMILIES:
        if family in words:
            return AudioModel(mode, family, family)
    return None


def _written_type(config: dict[str, Any]) -> str:
    """The type of the model, or the one that only its fields tell."""
    written = str(config.get("model_type") or config.get("architecture") or "").lower()
    if written:
        return written
    if {"istftnet", "plbert"} <= config.keys():
        return KOKORO
    if str(config.get("target") or "").endswith(_PARAKEET_CLASSES):
        return PARAKEET
    return ""


def _engine_mode(engine_type: str) -> AudioMode | None:
    """What the installed engine does with this type. Reads its list, without loading a model."""
    try:
        from mlx_audio.registry import classify_model
    except ImportError:
        return None
    return _ENGINE_MODES.get(classify_model(engine_type) or "")


def _is_chat_type(config: dict[str, Any]) -> bool:
    """Some chat models have the same type as an audio one, such as GLM."""
    from orchestrator.model_utils import _mlx_lm_supports_config

    return bool(config.get("model_type")) and _mlx_lm_supports_config(config)


def read_audio_model(model_path: Path | str) -> AudioModel | None:
    """The kind and the family of an audio model, or ``None`` for another model.

    Its files decide. The name of the folder only counts when they say nothing.
    """
    path = Path(model_path)
    config = read_config(path)
    engine_type = _written_type(config)
    if engine_type in _KNOWN:
        mode, family = _KNOWN[engine_type]
        return AudioModel(mode, family, engine_type)
    classes = " ".join(str(item) for item in config.get("architectures") or []).lower()
    model = _first_family(f"{engine_type} {classes}")
    if model or _is_chat_type(config):
        return model
    mode = _engine_mode(engine_type) if engine_type else None
    if mode:
        return AudioModel(mode, OTHER, engine_type)
    return _first_family(path.name.lower())


def _asks_for_code(path: Path) -> bool:
    for file in path.rglob("*config.json"):
        try:
            if json.loads(file.read_text(encoding="utf-8")).get("auto_map"):
                return True
        except (OSError, ValueError, AttributeError):
            continue
    return False


def _qwen3_version(model_path: Path) -> str:
    return str(read_config(model_path).get("tts_model_type") or "base")


def is_voice_described(model_path: Path) -> bool:
    """This model has no list of voices: a text describes the one to use (MLX-220)."""
    model = read_audio_model(model_path)
    return model is not None and model.family == QWEN3_TTS and _qwen3_version(model_path) == _DESCRIBED


def refusal_before_download(name: str, engine_type: str = "") -> str:
    """The same as ``refusal`` for a model of Hugging Face, whose name is all that is known. Empty: it can be tried."""
    words = re.split(r"[^a-z0-9]+", f"{name} {engine_type}".lower())
    copies = "chatterbox" in words or ({"qwen3", "tts", "base"} <= set(words))
    return _NEEDS_RECORDING if copies else ""


def refusal(model_path: Path | str) -> str:
    """Why Nadir cannot start this audio model. Empty when it can try."""
    path = Path(model_path)
    model = read_audio_model(path)
    if model is None or model.family in (KOKORO, WHISPER, PARAKEET):
        return ""
    if model.engine_type.startswith("chatterbox"):
        return _NEEDS_RECORDING
    if model.family == QWEN3_TTS:
        if _qwen3_version(path) not in ("custom_voice", _DESCRIBED):
            return _NEEDS_RECORDING
    return _NEEDS_CODE if _asks_for_code(path) else ""


def load_audio_model(model_path: Path, model: AudioModel) -> Any:
    """Load a model with the engine. Only the first families can get missing files from the internet.

    Raises:
        SystemExit: with a reason for the user, kept in the log of the model.
    """
    is_first = model.family in (KOKORO, WHISPER, PARAKEET)
    if is_first and model.family in model_path.name.lower():
        from mlx_audio.utils import load_model

        return load_model(str(model_path))
    if not is_first:
        # Read when the libraries load: nothing gets downloaded, and no code from the internet can run.
        os.environ["HF_HUB_OFFLINE"] = "1"
    if model.mode == "TTS":
        from mlx_audio.tts.utils import load_model as load_family
    else:
        from mlx_audio.stt.utils import load_model as load_family
    try:
        return load_family(model_path, model_type=model.engine_type)
    except ImportError as error:
        raise SystemExit(f"This model needs a part that Nadir does not have: {error.name}.") from error
    except Exception as error:
        raise SystemExit(
            f"The engine cannot load this model ({model.engine_type}): {error} "
            "A file may be missing: Nadir only uses the ones in the folder of the model."
        ) from error
