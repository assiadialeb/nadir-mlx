"""What a chat server uses when an app does not say: how the words are chosen, and the longest answer (MLX-191).

The first one that says something wins: the app, the options of the server, the author of the model
(``generation_config.json``), then the engine.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

from orchestrator.gpu_memory import gpu_limit_bytes
from orchestrator.memory_pressure import (
    TransformerShape,
    _estimate_weights_bytes,
    estimate_kv_cache_bytes,
    load_transformer_shape,
)
from orchestrator.model_utils import get_model_path
from orchestrator.prompt_cache import host_total_bytes

logger = logging.getLogger(__name__)

CHAT_MODES = ("TEXT", "MULTIMODAL")
YOURS, AUTHOR, THIS_MAC, ENGINE = "options", "author", "this_mac", "engine"

# Name of the option -> name in generation_config.json, and the values that both engines accept.
_SAMPLING = {
    "temp": ("temperature", 0.0, 2.0),
    "top_p": ("top_p", 0.0, 1.0),
    "top_k": ("top_k", 0, 1_000_000),
    "repetition_penalty": ("repetition_penalty", 0.01, 10.0),
}
SAMPLING_OPTIONS = tuple(_SAMPLING)
_ENGINE_VALUES = {"temp": 0.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}

_LONGEST_ANSWERS = (8192, 4096, 2048)
_SHORTEST_LIMIT = 1024
_UNKNOWN_MODEL_LIMIT = 2048
# Several answers are written at the same time, and the conversation needs room too.
_ANSWER_SHARE = 8
# When the limit of the Mac cannot be read.
_GPU_SHARE = 0.75


def author_settings(model_dir: Path) -> dict[str, float | int]:
    """The settings recommended by the author, by name of option. Empty when the file says nothing."""
    try:
        written = json.loads((model_dir / "generation_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(written, dict):
        return {}
    found = {}
    for option, (name, lowest, highest) in _SAMPLING.items():
        value = written.get(name)
        if _is_number(value) and lowest <= value <= highest:
            found[option] = int(value) if option == "top_k" else float(value)
    if written.get("do_sample") is False:
        # The author wants the most likely word each time, as mlx-vlm understands it.
        found["temp"] = 0.0
    return found


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def longest_answer(model_name: str, server_config: dict[str, Any] | None = None) -> int:
    """The longest answer that fits this model and the memory of this Mac."""
    shape = load_transformer_shape(model_name)
    free = _free_bytes(model_name)
    if shape is None or free is None:
        fitting = _UNKNOWN_MODEL_LIMIT
    else:
        fitting = next((size for size in _LONGEST_ANSWERS if _fits(shape, size, free)), _SHORTEST_LIMIT)
    limit = (server_config or {}).get("max_kv_size")
    # The engine refuses a question when it does not fit in this limit together with the longest answer.
    return min(fitting, max(1, int(limit) // 4)) if limit else fitting


def _free_bytes(model_name: str) -> int | None:
    limit = gpu_limit_bytes() or int((host_total_bytes() or 0) * _GPU_SHARE)
    return max(0, limit - _estimate_weights_bytes(model_name)) if limit else None


def _fits(shape: TransformerShape, tokens: int, free: int) -> bool:
    if shape.max_position_embeddings and tokens > shape.max_position_embeddings // 2:
        return False
    return estimate_kv_cache_bytes(shape, context_tokens=tokens) <= free // _ANSWER_SHARE


def values_when_empty(model_name: str, server_config: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """For each option left empty: the value that the server uses, and who chose it."""
    try:
        author = author_settings(get_model_path(model_name))
    except ValueError:
        author = {}
    sampling = {
        name: {"value": author[name], "source": AUTHOR} if name in author else {"value": value, "source": ENGINE}
        for name, value in _ENGINE_VALUES.items()
    }
    return {**sampling, "max_tokens": {"value": longest_answer(model_name, server_config), "source": THIS_MAC}}


def values_in_use(model_name: str, server_config: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """The value of each option, and who chose it: the user first."""
    config = server_config or {}
    chosen = {**(config.get("advanced") or {}), "max_tokens": config.get("max_tokens")}
    return {
        name: empty if chosen.get(name) is None else {"value": chosen[name], "source": YOURS}
        for name, empty in values_when_empty(model_name, config).items()
    }


def launch_flags(model_name: str, server_config: dict[str, Any]) -> dict[str, float | int]:
    """The command line of a chat server. What nobody chose is left to the engine."""
    used = {name: row["value"] for name, row in values_in_use(model_name, server_config).items() if row["source"] != ENGINE}
    if used.get("repetition_penalty") == 1:
        del used["repetition_penalty"]  # It changes nothing, and would slow down the answers.
    return {name.replace("_", "-"): value for name, value in used.items()}
