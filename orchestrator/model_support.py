"""How well Nadir supports a model: tuned, works with safe settings, or not supported (MLX-194).

For a model of this Mac, its files tell. Before a download, Hugging Face tells the name of the
architecture. It comes with the search: nothing more is asked for the models that Discover shows.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote

import requests

from orchestrator.huggingface_client import huggingface_get
from orchestrator.model_registry import get_registry_family, resolve_registry_family
from orchestrator.model_utils import engines_know, writes_text_only

logger = logging.getLogger(__name__)

TUNED, SAFE, NOT_SUPPORTED, UNKNOWN = "tuned", "safe", "none", "unknown"
LABELS = {
    TUNED: "Tuned for Nadir",
    SAFE: "Works with safe settings",
    NOT_SUPPORTED: "Not supported",
    UNKNOWN: "Support not known",
}
# The families that have their own settings in Nadir, and that were tried. The only list.
TUNED_FAMILIES = frozenset({
    "gemma4_vlm", "qwen4_vlm", "mistral5_vlm", "flux_lite", "whisper_stt", "parakeet_stt", "kokoro_tts",
})
_CHAT_MODES = ("TEXT", "MULTIMODAL")
_MOST_KEPT = 5000
# The architecture of each repository; empty when Hugging Face does not tell.
_configs: dict[str, dict[str, Any]] = {}


def _is_tuned(name: str, mode: str) -> bool:
    family = resolve_registry_family(name) or ""
    return family in TUNED_FAMILIES and mode in (get_registry_family(family) or {}).get("launch_modes", ())


def installed_support(name: str, mode: str, *, can_run: bool) -> str:
    """The level of a model of this Mac. ``can_run``: Nadir has an engine for its files."""
    if not can_run:
        return NOT_SUPPORTED
    return TUNED if _is_tuned(name, mode) else SAFE


# --- Before a download ---


def hub_support(name: str, mode: str, config: dict[str, Any], *, is_mlx: bool = True) -> str:
    """The level of a model of Hugging Face, from its name and its architecture."""
    level = _level(name, mode, config)
    # Another format (GGUF…) can have an architecture that Nadir knows, and files that it cannot read.
    return level if is_mlx or level == NOT_SUPPORTED else UNKNOWN


def _level(name: str, mode: str, config: dict[str, Any]) -> str:
    if mode not in _CHAT_MODES:
        # Its files do not always tell the architecture: Nadir only knows those that it tried.
        return TUNED if _is_tuned(name, mode) else UNKNOWN
    if not config.get("model_type"):
        return UNKNOWN
    engines = engines_know(config)
    if not engines:
        return NOT_SUPPORTED
    if "mlx-lm" not in engines and not ("mlx-vlm" in engines and (mode == "MULTIMODAL" or writes_text_only(config))):
        return UNKNOWN
    return TUNED if _is_tuned(name, mode) else SAFE


def not_supported_reason(config: dict[str, Any]) -> str:
    return f"No engine of Nadir knows its architecture: {config['model_type']}."


def _short(payload: dict[str, Any]) -> dict[str, Any]:
    config = payload.get("config")
    if not isinstance(config, dict):
        return {}
    return {key: config[key] for key in ("model_type", "architectures") if config.get(key)}


def remember_configs(payloads: Iterable[dict[str, Any]]) -> None:
    """Keep what the search says, so that a download asks nothing more."""
    if len(_configs) > _MOST_KEPT:
        _configs.clear()
    _configs.update({str(payload.get("id")): _short(payload) for payload in payloads})


def hub_config(repo_id: str) -> dict[str, Any]:
    """The architecture of a repository, asked once. Empty when it cannot be read."""
    if repo_id not in _configs:
        try:
            url = f"https://huggingface.co/api/models/{quote(repo_id)}"
            answer = huggingface_get(url, params={"expand": "config"}, timeout=8)
            payload = answer.json() if answer.ok else {}
        except (requests.RequestException, ValueError):
            logger.info("Hugging Face did not tell the architecture of %s", repo_id)
            return {}
        remember_configs([{**payload, "id": repo_id}])
    return _configs[repo_id]


def refuse_unknown_architecture(repo_id: str, mode: str) -> None:
    """Before a download.

    Raises:
        ValueError: no engine can run this model.
    """
    if mode not in _CHAT_MODES:
        return
    config = hub_config(repo_id)
    if hub_support(repo_id.split("/")[-1], mode, config) == NOT_SUPPORTED:
        raise ValueError(f"{repo_id} was not downloaded. {not_supported_reason(config)}")
