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

from orchestrator.audio_models import CHATTERBOX_VOICE, audio_mode, is_chatterbox, will_need_recording
from orchestrator.huggingface_client import huggingface_get
from orchestrator.model_registry import get_registry_family, resolve_registry_family
from orchestrator.model_utils import engines_know, rerank_engine, writes_text_only
from orchestrator.oq_format import oqh_refusal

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
# The voices and the transcriptions that were tried, without settings of their own.
_TRIED_FAMILIES = frozenset({"qwen3_tts", "qwen3_asr", "voxtral_stt"})
_CHAT_MODES = ("TEXT", "MULTIMODAL")
CANNOT_RANK = "Nadir cannot rank with this model. Choose a Qwen3-Reranker model that reads text."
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


def _refusal(name: str, config: dict[str, Any]) -> str:
    """What the name is enough to refuse, and what a word of the configuration refuses."""
    return oqh_refusal(name, config)


def asks_for_recording(name: str, config: dict[str, Any]) -> bool:
    """It only speaks with the voice of a recording."""
    return will_need_recording(name, str(config.get("model_type") or ""), has_voice=bool(config.get("has_voice")))


def hub_support(name: str, mode: str, config: dict[str, Any], *, is_mlx: bool = True) -> str:
    """The level of a model of Hugging Face, from its name and its architecture."""
    level = _level(name, mode, config)
    # Another format (GGUF…) can have an architecture that Nadir knows, and files that it cannot read.
    return level if is_mlx or level == NOT_SUPPORTED else UNKNOWN


def _level(name: str, mode: str, config: dict[str, Any]) -> str:
    if _refusal(name, config):
        return NOT_SUPPORTED
    if mode not in _CHAT_MODES:
        return _specialized_level(name, mode, config)
    if not config.get("model_type"):
        return UNKNOWN
    engines = engines_know(config)
    if not engines:
        return NOT_SUPPORTED
    if "mlx-lm" not in engines and not ("mlx-vlm" in engines and (mode == "MULTIMODAL" or writes_text_only(config))):
        return UNKNOWN
    return TUNED if _is_tuned(name, mode) else SAFE


def _specialized_level(name: str, mode: str, config: dict[str, Any]) -> str:
    if mode == "RERANKER" and config.get("architectures"):
        return SAFE if rerank_engine(name, config) else NOT_SUPPORTED
    # Its files do not always tell the architecture: Nadir only knows those that it tried.
    if _is_tuned(name, mode):
        return TUNED
    is_orpheus = "orpheus" in name.lower() and config.get("model_type") == "llama"
    is_tried = resolve_registry_family(name) in _TRIED_FAMILIES or is_orpheus or is_chatterbox(name, str(config.get("model_type") or ""))
    return SAFE if mode in ("TTS", "STT") and is_tried else UNKNOWN


def not_supported_reason(name: str, config: dict[str, Any], mode: str = "TEXT") -> str:
    if reason := _refusal(name, config):
        return reason
    if mode == "RERANKER":
        return CANNOT_RANK
    return f"No engine of Nadir knows its architecture: {config['model_type']}."


def _short(payload: dict[str, Any]) -> dict[str, Any]:
    config = payload.get("config")
    if not isinstance(config, dict):
        return {}
    short = {key: config[key] for key in ("model_type", "architectures", "omlx_oqh") if config.get(key)}
    files = {file.get("rfilename") for file in payload.get("siblings") or ()}
    if is_chatterbox("", str(config.get("model_type") or "")) and CHATTERBOX_VOICE in files:
        short["has_voice"] = True
    return short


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
            answer = huggingface_get(url, params={"expand": ["config", "siblings"]}, timeout=8)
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
    name = repo_id.split("/")[-1]
    # The name is enough for a voice, or for oQh: nothing is asked.
    is_asked = mode in (*_CHAT_MODES, "RERANKER") and not _refusal(name, {})
    config = hub_config(repo_id) if is_asked else {}
    if mode in _CHAT_MODES and config.get("model_type") and not engines_know(config):
        # The name did not tell that it is a voice.
        mode = audio_mode(config["model_type"]) or mode
    if hub_support(name, mode, config) == NOT_SUPPORTED:
        raise ValueError(f"{repo_id} was not downloaded. {not_supported_reason(name, config, mode)}")
