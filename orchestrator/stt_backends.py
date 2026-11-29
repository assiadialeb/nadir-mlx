"""STT backend detection for mlx-audio Whisper and Parakeet checkpoints."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from orchestrator.model_utils import CONFIG_JSON

SttBackend = Literal["whisper", "parakeet"]

STT_BACKENDS: tuple[SttBackend, ...] = ("whisper", "parakeet")

_WHISPER_TOKEN = re.compile(r"whisper", re.IGNORECASE)
_PARAKEET_TOKEN = re.compile(r"parakeet", re.IGNORECASE)


def _read_config(model_path: Path) -> dict:
    config_path = model_path / CONFIG_JSON
    if not config_path.is_file():
        return {}
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _config_blob(config: dict) -> str:
    model_type = str(config.get("model_type") or config.get("architecture") or "").lower()
    architectures = " ".join(str(item) for item in config.get("architectures", [])).lower()
    return f"{model_type} {architectures}".strip()


def detect_stt_backend(model_path: Path | str) -> SttBackend | None:
    """Return whisper/parakeet when the folder looks like a supported STT model."""
    path = Path(model_path)
    name = path.name.lower()
    config_blob = _config_blob(_read_config(path)) if path.is_dir() else ""

    if _PARAKEET_TOKEN.search(name) or "parakeet" in config_blob:
        return "parakeet"
    if _WHISPER_TOKEN.search(name) or "whisper" in config_blob:
        return "whisper"
    return None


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
