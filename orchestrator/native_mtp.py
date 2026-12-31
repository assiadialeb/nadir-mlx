"""The accelerator (MTP) inside some Qwen, Mistral 5 and Gemma 4 models, and the code that some Qwen4 need."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from orchestrator.model_utils import get_model_type, is_mistral5_model, resolve_model_dir

_QWEN4_TYPES = frozenset({"qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"})
_QWEN4_PREFIXES = ("mtp.", "model.mtp.", "language_model.mtp.")
_QWEN3_5_TYPES = frozenset({"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"})
_GEMMA4_TYPES = frozenset({"gemma4", "gemma4_unified"})
INNER_PREFIX = "language_model.mtp."
_MISTRAL5_PREFIXES = ("mtp_", INNER_PREFIX)
_INDEXES = ("model.safetensors.index.json", "consolidated.safetensors.index.json")
_CHAT_TEMPLATES = ("chat_template.jinja", "chat_template.json")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


@lru_cache(maxsize=64)
def _index_has(index: Path, _changed_at: int, prefixes: tuple[str, ...]) -> bool:
    """Kept in memory: the Models page asks each time, and the list of a large model takes 5 MB."""
    return any(name.startswith(prefixes) for name in _read_json(index).get("weight_map") or ())


def _has_weights(folder: Path, prefixes: tuple[str, ...]) -> bool:
    for index in (folder / name for name in _INDEXES):
        if index.is_file():
            return _index_has(index, index.stat().st_mtime_ns, prefixes)
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(str(folder / "model.safetensors"), framework="np") as weights:
            return any(name.startswith(prefixes) for name in weights.keys())
    except (OSError, SafetensorError):
        return False


def is_qwen4(folder: Path) -> bool:
    return get_model_type(folder) in _QWEN4_TYPES


def model_type_of(folder: Path) -> str:
    return get_model_type(folder) or ""


def has_gemma4_drafter(folder: Path) -> bool:
    """Most Gemma 4 models have their accelerator in another folder. Some carry it, with its settings (MLX-277)."""
    if model_type_of(folder) not in _GEMMA4_TYPES:
        return False
    text = _read_json(folder / "config.json").get("text_config")
    return isinstance(text, dict) and "mtp_assistant_config" in text and _has_weights(folder, (INNER_PREFIX,))


def has_inner_drafter(folder: Path) -> bool:
    """True when the accelerator lies where mlx-vlm does not look for it."""
    is_known = model_type_of(folder) in _QWEN3_5_TYPES and _has_weights(folder, (INNER_PREFIX,))
    return is_known or has_gemma4_drafter(folder)


def _mtp_prefixes(folder: Path) -> tuple[str, ...]:
    if is_qwen4(folder) or model_type_of(folder) in _QWEN3_5_TYPES:
        return _QWEN4_PREFIXES
    return _MISTRAL5_PREFIXES if is_mistral5_model(folder) else ()


def includes_mtp(folder: Path) -> bool:
    """True when a model can speed itself up: it is then its own draft model."""
    prefixes = _mtp_prefixes(folder)
    return bool(prefixes) and _has_weights(folder, prefixes) or has_gemma4_drafter(folder)


def lacks_mtp(folder: Path) -> bool:
    """True for a Qwen or Mistral 5 model without its accelerator: it cannot be a draft model."""
    return bool(_mtp_prefixes(folder)) and not includes_mtp(folder)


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
