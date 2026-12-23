"""Qwen4 models: the accelerator that some versions include, and the code that others need."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from orchestrator.model_utils import get_model_type, resolve_model_dir

_QWEN4_TYPES = frozenset({"qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"})
_MTP_PREFIXES = ("mtp.", "model.mtp.", "language_model.mtp.")
_CHAT_TEMPLATES = ("chat_template.jinja", "chat_template.json")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _weight_names(folder: Path) -> list[str]:
    names = _read_json(folder / "model.safetensors.index.json").get("weight_map")
    if names:
        return list(names)
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(str(folder / "model.safetensors"), framework="np") as weights:
            return list(weights.keys())
    except (OSError, SafetensorError):
        return []


def is_qwen4(folder: Path) -> bool:
    return get_model_type(folder) in _QWEN4_TYPES


def includes_mtp(folder: Path) -> bool:
    """True when a Qwen4 model can speed itself up: it is then its own draft model."""
    return is_qwen4(folder) and any(name.startswith(_MTP_PREFIXES) for name in _weight_names(folder))


def folder_includes_mtp(folder_name: str) -> bool:
    try:
        return includes_mtp(resolve_model_dir(folder_name))
    except ValueError:
        return False


def needs_model_code(folder_name: str) -> bool:
    """True when a Qwen4 model writes its conversations with Python code of its own."""
    try:
        folder = resolve_model_dir(folder_name)
        if not is_qwen4(folder):
            return False
    except ValueError:
        return False
    tokenizer = _read_json(folder / "tokenizer_config.json")
    has_template = tokenizer.get("chat_template") or any((folder / name).is_file() for name in _CHAT_TEMPLATES)
    return bool((tokenizer.get("auto_map") or {}).get("AutoTokenizer")) and not has_template
