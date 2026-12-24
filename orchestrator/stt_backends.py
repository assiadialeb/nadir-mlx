"""STT backend detection for the mlx-audio transcription models."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from orchestrator.audio_models import read_audio_model

SttBackend = Literal["whisper", "parakeet", "qwen3_asr", "voxtral_realtime", "other"]

STT_BACKENDS: tuple[SttBackend, ...] = ("whisper", "parakeet", "qwen3_asr", "voxtral_realtime", "other")

_WHISPER_TOKEN = re.compile(r"whisper", re.IGNORECASE)
_PARAKEET_TOKEN = re.compile(r"parakeet", re.IGNORECASE)


def detect_stt_backend(model_path: Path | str) -> SttBackend | None:
    """Return the family of a transcription model, or ``None`` for another model."""
    model = read_audio_model(model_path)
    return model.family if model and model.mode == "STT" else None  # type: ignore[return-value]


def is_stt_backend_name(folder_name: str) -> bool:
    """Return True when a folder/repo name matches a known STT backend token."""
    return bool(_WHISPER_TOKEN.search(folder_name) or _PARAKEET_TOKEN.search(folder_name))


def has_stt_weights(model_path: Path) -> bool:
    """Return True when the folder contains loadable MLX weight files."""
    if (model_path / "model.safetensors").is_file():
        return True
    if (model_path / "weights.npz").is_file():
        return True
    return bool(list(model_path.glob("*.safetensors")))
