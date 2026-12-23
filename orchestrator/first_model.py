"""The first start: three models to choose from, and the first one starts by itself (MLX-159)."""

from __future__ import annotations

import logging
from importlib.util import find_spec
from typing import Any

from orchestrator.instance_background import start_instance_in_background
from orchestrator.mac_model_fit import classify_mac_fit, load_mac_hardware_profile
from orchestrator.model_rows import model_kind, model_modes
from orchestrator.model_registry import apply_registry_server_defaults
from orchestrator.models import InferenceInstance, ModelDownload
from orchestrator.server_config_schema import build_default_server_config
from orchestrator.ui_selectors import format_disk_size, list_installed_models, main_mode

logger = logging.getLogger(__name__)

# For each use, the largest first: (repository, size of the files in bytes).
_CHAT = (
    ("mlx-community/gemma-4-12B-it-4bit", 6_770_000_000),
    ("mlx-community/gemma-4-e4b-it-4bit", 5_180_000_000),
    ("mlx-community/gemma-4-e2b-it-4bit", 3_580_000_000),
)
_SPEECH = (("mlx-community/whisper-large-v3-turbo-asr-fp16", 1_620_000_000),)
_IMAGES = (("mlx-community/Flux-1.lite-8B-MLX-Q4", 7_510_000_000),)
_USES = (
    ("MULTIMODAL", "Chat and write", "Gemma answers questions, and understands pictures.", _CHAT),
    ("STT", "Turn speech into text", "Whisper writes down recordings in many languages.", _SPEECH),
    ("IMAGE", "Create images", "Flux draws a picture from a description.", _IMAGES),
)
# A model needs a little more memory than its files.
_MEMORY_FACTOR = 1.2


def first_choices() -> list[dict[str, Any]]:
    """One model for each use, chosen for the memory of this Mac."""
    downloads = {item.repo_id: item for item in ModelDownload.objects.all()}
    return [
        _choice(mode, title, text, models, downloads)
        for mode, title, text, models in _USES
        if mode != "IMAGE" or find_spec("mflux")
    ]


def _choice(mode: str, title: str, text: str, models, downloads: dict[str, ModelDownload]) -> dict[str, Any]:
    profile = load_mac_hardware_profile()
    fits = [classify_mac_fit(int(size * _MEMORY_FACTOR), profile) for _repo, size in models]
    rank = next((index for index, fit in enumerate(fits) if fit.tier == "comfortable"), len(models) - 1)
    repo_id, size = models[rank]
    download = downloads.get(repo_id)
    return {
        **model_kind(mode),
        "title": title,
        "text": text,
        "repo_id": repo_id,
        "note": " · ".join(part for part in (format_disk_size(size), fits[rank].label) if part),
        "error": download.error_message if download and download.status == "FAILED" else "",
    }


def start_if_first(folder_name: str) -> None:
    """Start a model that was just downloaded, when this Mac has no other one."""
    try:
        models = list_installed_models()
        if InferenceInstance.objects.exists() or [model["name"] for model in models] != [folder_name]:
            return
        if model_modes(models[0]):
            mode = main_mode(models[0])
            config = apply_registry_server_defaults(mode, folder_name, build_default_server_config(mode))
            start_instance_in_background(folder_name, None, mode, config)
    except Exception:
        # The model is there: its switch starts it, and tells what is wrong.
        logger.exception("The first model could not be started")
