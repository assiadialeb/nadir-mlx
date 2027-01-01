"""How much a model thinks before it answers (MLX-187).

Most models think or not: one switch is enough. Mistral 5 always thinks, and has levels.
"""

from __future__ import annotations

from typing import Any

from orchestrator.model_utils import is_mistral5_model, resolve_model_dir
from orchestrator.models import InferenceInstance
from orchestrator.server_config_schema import read_enable_thinking_from_server_config

MISTRAL5_LEVELS = ("low", "high", "max")
# What the model uses when nobody chose.
STANDARD_LEVEL = "high"
# From the least to the most, with the words of the different APIs.
_RANKS = {
    "none": 0, "off": 0, "disable": 0, "disabled": 0, "minimal": 0,
    "low": 1, "medium": 2, "high": 3, "xhigh": 4, "max": 5,
}


def reasoning_levels(model_name: str) -> tuple[str, ...]:
    """The levels of a model that always thinks; empty for the others."""
    try:
        path = resolve_model_dir(model_name)
    except ValueError:
        return ()
    return MISTRAL5_LEVELS if is_mistral5_model(path) else ()


def reasoning_choices(instance: InferenceInstance) -> tuple[str, ...]:
    """What a specialized model can choose: a level, or off and on."""
    if instance.mac_id:
        levels = tuple(instance.facts["reasoning_levels"])
    else:
        levels = reasoning_levels(instance.model_name) if instance.launch_mode == "MULTIMODAL" else ()
    return levels or ("off", "on")


def thinks(instance: InferenceInstance, chosen: str = "") -> bool:
    """Whether the answers of this server start with a reasoning.

    ``chosen``: the reasoning of a specialized model; empty when it leaves the choice to the server.
    """
    if instance.launch_mode == "MULTIMODAL" and reasoning_levels(instance.model_name):
        return True
    if chosen:
        return chosen != "off"
    return read_enable_thinking_from_server_config(instance.launch_mode, instance.server_config)


def reasoning_in_use(instance: InferenceInstance) -> str:
    """The choice of the server, in the words of ``reasoning_choices``."""
    choices = reasoning_choices(instance)
    if choices == ("off", "on"):
        return "on" if thinks(instance) else "off"
    return str((instance.server_config or {}).get("reasoning_effort") or STANDARD_LEVEL)


def _part(body: dict[str, Any], name: str) -> dict[str, Any]:
    value = body.get(name)
    return value if isinstance(value, dict) else {}


def _word(value: Any) -> str:
    """``false`` asks for no reasoning. ``true`` does not say how much."""
    if value is False:
        return "none"
    return value.strip().lower() if isinstance(value, str) else ""


def asked_level(body: dict[str, Any]) -> str:
    """What the app asks for, in the words of its API; empty when it does not say."""
    template = _part(body, "chat_template_kwargs")
    words = (
        body.get("reasoning_effort"),  # OpenAI chat
        _part(body, "reasoning").get("effort"),  # OpenAI Responses
        _part(body, "output_config").get("effort"),  # Anthropic
        _part(body, "thinking").get("type"),  # Anthropic
        body.get("think"),  # Ollama
        template.get("reasoning_effort"),
        template.get("enable_thinking"),
    )
    return next((word for word in map(_word, words) if word in _RANKS), "")


def level_for(levels: tuple[str, ...], chosen: str, body: dict[str, Any]) -> str | None:
    """The level to give to the model: the one of the app, or the one chosen in the options.

    None for a model without levels, and when nobody chose: the model then uses its own.
    """
    word = asked_level(body) or chosen
    if not levels or word not in _RANKS:
        return None
    # Between two levels, the one that thinks more.
    return min(levels, key=lambda level: (abs(_RANKS[level] - _RANKS[word]), -_RANKS[level]))
