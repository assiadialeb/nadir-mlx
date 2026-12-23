"""Bootstrap Hugging Face Whisper assets for legacy MLX .npz checkpoints."""

from __future__ import annotations

import json
import re
from pathlib import Path

from orchestrator.model_utils import CONFIG_JSON

WHISPER_ASSET_FILENAMES: tuple[str, ...] = (
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "normalizer.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "generation_config.json",
)


def is_legacy_mlx_whisper_checkpoint(model_path: Path) -> bool:
    """Return True for mlx-examples style Whisper folders (weights.npz only)."""
    if not model_path.is_dir():
        return False
    if not (model_path / "weights.npz").is_file():
        return False
    if (model_path / "model.safetensors").is_file():
        return False
    if (model_path / "model.safetensors.index.json").is_file():
        return False
    config = model_path / CONFIG_JSON
    if not config.is_file():
        return False
    return True


# First match wins: English-only names also contain the multilingual ones.
_PROCESSOR_REPO_BY_NAME = (
    (re.compile(r"small[.-]en"), "openai/whisper-small.en"),
    (re.compile(r"tiny[.-]en"), "openai/whisper-tiny.en"),
    (re.compile(r"base[.-]en"), "openai/whisper-base.en"),
    (re.compile(r"medium[.-]en"), "openai/whisper-medium.en"),
    (re.compile(r"large[-_]v3|\blarge\b"), "openai/whisper-large-v3"),
    (re.compile(r"\bmedium\b"), "openai/whisper-medium"),
    (re.compile(r"\bsmall\b"), "openai/whisper-small"),
    (re.compile(r"\btiny\b"), "openai/whisper-tiny"),
    (re.compile(r"\bbase\b"), "openai/whisper-base"),
)


def resolve_legacy_whisper_processor_repo(folder_name: str) -> str | None:
    """Map mlx-community legacy Whisper folder names to OpenAI processor repos."""
    name = folder_name.lower()
    for pattern, repo in _PROCESSOR_REPO_BY_NAME:
        if pattern.search(name):
            return repo
    return None


def has_whisper_processor_assets(model_path: Path) -> bool:
    return (model_path / "preprocessor_config.json").is_file()


def ensure_whisper_hf_assets(model_path: Path | str) -> None:
    """Download missing tokenizer/processor files for legacy MLX Whisper checkpoints."""
    path = Path(model_path).resolve()
    if has_whisper_processor_assets(path):
        return

    processor_repo = resolve_legacy_whisper_processor_repo(path.name)
    if processor_repo is None:
        raise ValueError(
            f"Whisper model '{path.name}' is missing preprocessor/tokenizer files "
            "required by mlx-audio. Use a full mlx-community checkpoint such as "
            "whisper-large-v3-turbo-asr-fp16, or a known whisper-*-mlx folder name."
        )

    from huggingface_hub import hf_hub_download

    from orchestrator.huggingface_client import huggingface_key

    for filename in WHISPER_ASSET_FILENAMES:
        target = path / filename
        if target.is_file():
            continue
        try:
            hf_hub_download(
                processor_repo,
                filename,
                local_dir=str(path),
                token=huggingface_key(),
            )
        except Exception:
            continue

    if not has_whisper_processor_assets(path):
        raise ValueError(
            f"Failed to bootstrap Whisper processor assets for '{path.name}' "
            f"from {processor_repo}."
        )


def _has_readable_config(path: Path) -> bool:
    try:
        json.loads((path / CONFIG_JSON).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return True


def is_stt_servable(model_path: Path | str) -> bool:
    """Return True when mlx-audio can transcribe with this local folder."""
    from orchestrator.stt_backends import detect_stt_backend, has_stt_weights

    path = Path(model_path)
    if not has_stt_weights(path) or not _has_readable_config(path):
        return False

    backend = detect_stt_backend(path)
    if backend == "parakeet":
        return True
    if backend != "whisper":
        return False

    return has_whisper_processor_assets(path) or (
        is_legacy_mlx_whisper_checkpoint(path)
        and resolve_legacy_whisper_processor_repo(path.name) is not None
    )
