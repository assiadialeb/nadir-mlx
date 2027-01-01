"""Models made to translate (MLX-319).

They read one text at a time, with the codes of its two languages, and refuse everything else: a question, an
instruction, a conversation. Their own template says so, and holds the languages that they know.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from orchestrator.model_utils import chat_template, resolve_model_dir

if TYPE_CHECKING:
    from orchestrator.models import InferenceInstance

TRANSLATION = "TRANSLATION"
# In the requests of the apps, as the template of the model names them. Then in the options of Nadir.
SOURCE, TARGET = "source_lang_code", "target_lang_code"
SOURCE_OPTION, TARGET_OPTION = "source_language", "target_language"
# When a request without languages goes straight to the engine, and for the tests of Nadir itself.
SAMPLE = {SOURCE: "en", TARGET: "fr"}

# What to ask Hugging Face for, when the user only chose this kind.
HUB_WORDS = "translategemma"

_ENTRY = re.compile(r'"([A-Za-z]{2,3}(?:-[\w-]+)?)"\s*:\s*"([^"\n]+)"')
_HUB_NAME = re.compile(r"translate-?gemma(?!.*immersive)", re.IGNORECASE)
# The menus show one line for each language, and these ones, that are written in another way.
_VARIANTS = {
    "en-GB": "English (United Kingdom)", "en-US": "English (United States)", "es-MX": "Spanish (Mexico)",
    "fr-CA": "French (Canada)", "pt-BR": "Portuguese (Brazil)", "pt-PT": "Portuguese (Portugal)",
    "sr-Latn": "Serbian (Latin alphabet)", "zh-Hans": "Chinese (simplified)", "zh-Hant": "Chinese (traditional)",
}


@dataclass(frozen=True)
class Translation:
    """The languages that a model knows, and those of its options."""

    languages: Mapping[str, str] = field(repr=False)
    source_language: str = ""
    target_language: str = ""


@lru_cache(maxsize=32)
def languages_in(template: str) -> dict[str, str]:
    """The languages of a template, by code; empty for a model that is not made to translate."""
    return dict(_ENTRY.findall(template)) if SOURCE in template and TARGET in template else {}


def languages_of(model_name: str) -> dict[str, str]:
    """The languages of a model of this Mac."""
    try:
        return languages_in(chat_template(str(resolve_model_dir(model_name))))
    except ValueError:
        return {}


def instance_languages(instance: InferenceInstance) -> dict[str, str]:
    """``languages_of``, on every Mac. A helper only says those of the menus."""
    if instance.mac_id:
        return instance.facts.get("languages") or {}
    return languages_of(instance.model_name) if instance.launch_mode == "MULTIMODAL" else {}


def translation_of(instance: InferenceInstance) -> Translation | None:
    """None for a model that is not made to translate."""
    languages = instance_languages(instance)
    config = instance.server_config or {}
    return Translation(languages, config.get(SOURCE_OPTION) or "", config.get(TARGET_OPTION) or "") if languages else None


def looks_like_translation(name: str) -> bool:
    """For a model of Hugging Face, whose template is not here yet."""
    return _HUB_NAME.search(name) is not None


def menu_of(languages: dict[str, str]) -> dict[str, str]:
    """The languages to choose from, by name: without the many regions that change nothing."""
    shown = {
        code: _VARIANTS.get(code, name) for code, name in languages.items()
        if code in _VARIANTS or "-" not in code or code.split("-")[0] not in languages
    }
    return dict(sorted(shown.items(), key=lambda item: item[1]))


def known_code(code: Any, languages: dict[str, str]) -> str:
    """The code as the model writes it, or the one of the language without its region. Empty when it does not know it."""
    written = str(code or "").strip().replace("_", "-").casefold()
    known = {one.casefold(): one for one in languages}
    return known.get(written) or known.get(written.split("-")[0], "")
