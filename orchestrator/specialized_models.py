"""One loaded model under several names, each with its own instructions and settings (MLX-185).

They are kept in ``server_config["specialized"]``. Only the gateway uses them: the engine knows one model.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

from orchestrator.gateway_aliases import normalize_gateway_alias, validate_gateway_alias_format
from orchestrator.protection import checked_names
from orchestrator.skills import checked_skill_names, text_of_skills_on

MOST = 20
LONGEST_PROMPT = 50_000
LONGEST_ANSWER = 131_072
# "on" and "off" for most models; the others are the levels of those that always think.
REASONING = ("", "off", "on", "low", "high", "max")


@dataclass(frozen=True)
class SpecializedModel:
    """What a name adds to the model. An empty value leaves the choice to the options of the model."""

    name: str
    system_prompt: str = ""
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning: str = ""
    # The protection rules that this name follows (MLX-186).
    protection: tuple[str, ...] = ()
    # A summary replaces the start of a long conversation (MLX-213).
    summarize: bool = False
    # Their text follows the instructions (MLX-254).
    skills: tuple[str, ...] = ()

    @property
    def instructions(self) -> str:
        """What this name adds to each request. The skills are read now: a change of a skill needs no restart."""
        return "\n\n".join(filter(None, [self.system_prompt, text_of_skills_on(self.skills)]))


# A Mac with a newer version of Nadir can say more.
_FIELDS = frozenset(field.name for field in fields(SpecializedModel))


def specialized_models(server_config: dict[str, Any] | None) -> list[SpecializedModel]:
    items = (server_config or {}).get("specialized") or []
    return [SpecializedModel(**{key: value for key, value in item.items() if key in _FIELDS}) for item in items]


def find_specialized(server_config: dict[str, Any] | None, name: str) -> SpecializedModel | None:
    wanted = normalize_gateway_alias(name).casefold()
    return next((model for model in specialized_models(server_config) if model.name.casefold() == wanted), None)


def checked_specialized(items: Any, used_names: list[str]) -> list[dict[str, Any]]:
    """The list to store. ``used_names``: the other names of the same model.

    Raises:
        ValueError: with a message for the user.
    """
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("The specialized models must be a list.")
    if len(items) > MOST:
        raise ValueError(f"A model can have {MOST} specialized models at most.")
    taken = {name.casefold() for name in used_names}
    checked = []
    for item in items:
        model = _checked(item)
        if model.name.casefold() in taken:
            raise ValueError(f"The name '{model.name}' is already used by this model.")
        taken.add(model.name.casefold())
        # 0 is a temperature, and equals False.
        checked.append({
            key: value for key, value in asdict(model).items() if value is not False and value not in (None, "", ())
        })
    return checked


def _checked(item: dict[str, Any]) -> SpecializedModel:
    name = normalize_gateway_alias(str(item.get("name") or ""))
    if not name:
        raise ValueError("Give a name to each specialized model.")
    validate_gateway_alias_format(name)
    prompt = str(item.get("system_prompt") or "").strip()
    if len(prompt) > LONGEST_PROMPT:
        raise ValueError(f"{name}: the instructions are too long ({LONGEST_PROMPT} characters at most).")
    reasoning = str(item.get("reasoning") or "")
    if reasoning not in REASONING:
        raise ValueError(f"{name}: unknown reasoning '{reasoning}'.")
    longest = _number(item.get("max_tokens"), f"{name}: the longest answer", 1, LONGEST_ANSWER)
    model = SpecializedModel(
        name=name,
        system_prompt=prompt,
        temperature=_number(item.get("temperature"), f"{name}: the temperature", 0, 2),
        max_tokens=None if longest is None else int(longest),
        reasoning=reasoning,
        protection=tuple(checked_names(item.get("protection") or [])),
        summarize=item.get("summarize") is True,
        skills=checked_skill_names(item.get("skills") or [], name),
    )
    if model == SpecializedModel(name=name):
        raise ValueError(f"{name}: write its instructions, choose a skill, or choose a setting.")
    return model


def _number(value: Any, what: str, lowest: float, highest: float) -> float | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if isinstance(value, bool) or not lowest <= number <= highest:
        raise ValueError(f"{what} must be a number from {lowest} to {highest}.")
    return number
