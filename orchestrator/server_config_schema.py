"""Server configuration schema, validation, and UI field metadata."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

from orchestrator.lifecycle_selectors import (
    DEFAULT_IDLE_MINUTES,
    LIFECYCLE_MODE_ALWAYS_ON,
    LIFECYCLE_MODE_CHOICES,
    MAX_IDLE_MINUTES,
    MIN_IDLE_MINUTES,
)
from orchestrator.kokoro_voices import (
    DEFAULT_KOKORO_LANG_CODE,
    DEFAULT_KOKORO_VOICE,
    KOKORO_LANG_CODES,
    KOKORO_VOICES,
)
from orchestrator.gateway_aliases import (
    normalize_gateway_alias,
    normalize_gateway_aliases_list,
    validate_gateway_alias_format,
)
from orchestrator.answer_defaults import CHAT_MODES, SAMPLING_OPTIONS
from orchestrator.model_registry import apply_registry_server_defaults
from orchestrator.mtp_draft_validation import validate_mtp_draft_advanced
from orchestrator.protection import checked_names
from orchestrator.specialized_models import checked_specialized
from orchestrator.image_loras import LORAS, read_loras
from orchestrator.personal_voices import VOICES_PATH
from orchestrator.translation import SOURCE_OPTION, TARGET_OPTION, languages_of, menu_of
from orchestrator.voice_options import fields_of_family, personal_voices

LaunchModeId = Literal["TEXT", "MULTIMODAL", "EMBEDDING", "RERANKER", "IMAGE", "TTS", "STT"]
ALL_LAUNCH_MODES: tuple[str, ...] = (
    "TEXT",
    "MULTIMODAL",
    "EMBEDDING",
    "RERANKER",
    "IMAGE",
    "TTS",
    "STT",
)

# "on_off": a menu for a setting that is true or false.
FieldWidget = Literal["text", "number", "select", "checkbox", "on_off", "resource"]
THINKING_BUDGET = "thinking_budget"


@dataclass(frozen=True)
class ConfigFieldSpec:
    name: str
    label: str
    widget: FieldWidget
    modes: tuple[str, ...]
    default: Any = None
    required: bool = False
    placeholder: str = ""
    help_text: str = ""
    choices: tuple[tuple[str, str], ...] = ()
    min_value: int | float | None = None
    max_value: int | float | None = None
    # Browsers count steps of 1 from min_value when unset, which rejects decimals.
    step: int | float | None = None
    advanced_only: bool = False
    resource_type: str = ""


COMMON_FIELDS: tuple[ConfigFieldSpec, ...] = (
    ConfigFieldSpec(
        name="host",
        label="Direct access",
        widget="select",
        modes=ALL_LAUNCH_MODES,
        default=None,
        choices=(
            ("127.0.0.1", "This Mac only (127.0.0.1)"),
            ("0.0.0.0", "All devices, without a key (0.0.0.0)"),
        ),
        help_text=(
            "Your apps use the address shown in the sidebar. With direct access, "
            "every device of the network can use this model without a key."
        ),
    ),
    ConfigFieldSpec(
        name="model_id",
        label="Name in your apps",
        widget="text",
        modes=("TEXT", "MULTIMODAL", "EMBEDDING", "RERANKER", "IMAGE", "TTS", "STT"),
        placeholder="Auto",
        help_text="What your apps send as the model name. Empty: the name of its folder.",
    ),
    ConfigFieldSpec(
        name="gateway_aliases",
        label="Other names",
        widget="text",
        modes=ALL_LAUNCH_MODES,
        placeholder="dev-alias, prod-alias",
        help_text="Separated by commas.",
    ),
)

MODE_FIELDS: tuple[ConfigFieldSpec, ...] = (
    # Only for a model made to translate, with its own languages: see _fields_of_translation.
    ConfigFieldSpec(
        name=SOURCE_OPTION,
        label="Translate from",
        widget="select",
        modes=("MULTIMODAL",),
        help_text="The language of the texts, when the app does not say.",
    ),
    ConfigFieldSpec(
        name=TARGET_OPTION,
        label="Translate into",
        widget="select",
        modes=("MULTIMODAL",),
        help_text="When the app does not say.",
    ),
    ConfigFieldSpec(
        name="max_tokens",
        label="Longest answer (tokens)",
        widget="number",
        modes=("TEXT", "MULTIMODAL"),
        min_value=1,
        max_value=131_072,
        help_text="When the app does not say.",
    ),
    ConfigFieldSpec(
        name="temp",
        label="Temperature",
        widget="number",
        modes=("TEXT", "MULTIMODAL"),
        min_value=0.0,
        max_value=2.0,
        step=0.01,
        help_text="Low is steady, high is inventive.",
    ),
    ConfigFieldSpec(
        name="top_p",
        label="Likely words only (top_p)",
        widget="number",
        modes=("TEXT", "MULTIMODAL"),
        min_value=0.0,
        max_value=1.0,
        step=0.01,
        help_text="1 keeps every word.",
    ),
    ConfigFieldSpec(
        name="top_k",
        label="Number of words to choose from (top_k)",
        widget="number",
        modes=("TEXT", "MULTIMODAL"),
        min_value=0,
        max_value=200,
        help_text="0: no limit.",
    ),
    ConfigFieldSpec(
        name="repetition_penalty",
        label="Avoid repetition (repetition_penalty)",
        widget="number",
        modes=("TEXT", "MULTIMODAL"),
        min_value=0.5,
        max_value=2.0,
        step=0.01,
        help_text="1 does nothing. A little more than 1 avoids repeated words.",
    ),
    ConfigFieldSpec(
        name="max_concurrent_upstream",
        label="Requests at the same time",
        widget="number",
        modes=("TEXT", "MULTIMODAL"),
        placeholder="Auto",
        min_value=0,
        max_value=512,
        help_text=(
            "The others wait for their turn. 0: no limit. "
            "Empty: the value of the settings."
        ),
    ),
    ConfigFieldSpec(
        name="max_kv_size",
        label="Memory for the conversation (tokens)",
        widget="number",
        modes=("MULTIMODAL",),
        placeholder="Auto",
        min_value=512,
        max_value=1_000_000,
        help_text="A limit helps with large models.",
    ),
    ConfigFieldSpec(
        name="prompt_cache",
        label="Remember the start of conversations",
        widget="checkbox",
        modes=("MULTIMODAL",),
        default=True,
        help_text=(
            "The next answers start sooner. Uses more memory; nothing is written on the disk."
        ),
    ),
    # Only the gateway reads it (MLX-213).
    ConfigFieldSpec(
        name="summarize",
        label="Summarize long conversations",
        widget="checkbox",
        modes=("TEXT", "MULTIMODAL"),
        default=False,
        help_text=(
            "For the requests of your apps. Near the limit of the model, a summary replaces the first messages. "
            "It loses details and takes time."
        ),
    ),
    ConfigFieldSpec(
        name="trust_remote_code",
        label="Allow the code of the model",
        widget="checkbox",
        modes=("TEXT", "MULTIMODAL"),
        default=False,
        help_text=(
            "Warning: this runs Python code downloaded from Hugging Face. "
            "Only for models you trust."
        ),
    ),
    ConfigFieldSpec(
        name="enable_thinking",
        label="Reasoning",
        widget="on_off",
        modes=("TEXT", "MULTIMODAL"),
        default=False,
        choices=(("off", "Off"), ("on", "On")),
        help_text="Slower, and better on hard questions. The app receives the reasoning too.",
    ),
    ConfigFieldSpec(
        name=THINKING_BUDGET,
        label="Longest reasoning (tokens)",
        widget="number",
        modes=("MULTIMODAL",),
        placeholder="No limit",
        help_text=(
            "Then the model answers. Keep it well below the longest answer, which counts both. "
            "It also applies when a specialized model or an app turns the reasoning on."
        ),
        min_value=1,
        max_value=32_768,
    ),
    # In place of the former, for the models that always think: see reasoning_levels.py.
    ConfigFieldSpec(
        name="reasoning_effort",
        label="Reasoning",
        widget="select",
        modes=("MULTIMODAL",),
        choices=(("", "Standard (high)"), ("low", "Low"), ("high", "High"), ("max", "Max")),
        help_text="This model always thinks before it answers. Low is the fastest. An app can ask for another level.",
    ),
    ConfigFieldSpec(
        name="disable_batching",
        label="One document at a time",
        widget="checkbox",
        modes=("RERANKER",),
        default=False,
        help_text="Slower. For models that fail with several.",
    ),
    ConfigFieldSpec(
        name="default_quality",
        label="Quality",
        widget="select",
        modes=("IMAGE",),
        default="balanced",
        choices=(
            ("fast", "Fast"),
            ("balanced", "Balanced"),
            ("quality", "Quality"),
        ),
        help_text="When the app does not say.",
    ),
    ConfigFieldSpec(
        name="voice_id",
        label="Voice",
        widget="select",
        modes=("TTS",),
        default=DEFAULT_KOKORO_VOICE,
        choices=KOKORO_VOICES,
        help_text="When the app does not say.",
    ),
    ConfigFieldSpec(
        name="voice_description",
        label="Description of the voice",
        widget="text",
        modes=("TTS",),
        placeholder="Female, 40 years old, alto voice, calm",
        help_text="When the app does not say. Age, tone, pace, mood… The voice changes a little at each request.",
    ),
    ConfigFieldSpec(
        name="speaking_rate",
        label="Speed",
        widget="number",
        modes=("TTS",),
        default=1.0,
        placeholder="1.0",
        min_value=0.25,
        max_value=4.0,
        step=0.05,
        help_text="1 is the normal speed.",
    ),
    ConfigFieldSpec(
        name="lang_code",
        label="Language",
        widget="select",
        modes=("TTS",),
        default=DEFAULT_KOKORO_LANG_CODE,
        choices=KOKORO_LANG_CODES,
        help_text="How the text is pronounced.",
    ),
    ConfigFieldSpec(
        name="language",
        label="Language",
        widget="text",
        modes=("STT",),
        placeholder="Auto",
        help_text="For example en or fr. Empty: detected by itself.",
    ),
    ConfigFieldSpec(
        name="chunk_duration",
        label="Length of each part (seconds)",
        widget="number",
        modes=("STT",),
        default=30.0,
        placeholder="30",
        min_value=1.0,
        max_value=120.0,
        step=0.5,
        help_text="The recording is cut in parts of this length.",
    ),
)

OPS_FIELDS: tuple[ConfigFieldSpec, ...] = (
    ConfigFieldSpec(
        name="lifecycle_mode",
        label="When not in use",
        widget="select",
        modes=ALL_LAUNCH_MODES,
        default=LIFECYCLE_MODE_ALWAYS_ON,
        choices=LIFECYCLE_MODE_CHOICES,
        help_text="Sleep: leaves memory, and wakes up at the next request.",
    ),
    ConfigFieldSpec(
        name="idle_minutes",
        label="Sleep after (minutes)",
        widget="number",
        modes=ALL_LAUNCH_MODES,
        default=DEFAULT_IDLE_MINUTES,
        min_value=MIN_IDLE_MINUTES,
        max_value=MAX_IDLE_MINUTES,
        help_text="From 5 to 1440.",
    ),
    ConfigFieldSpec(
        name="pinned",
        label="Never stop to free memory",
        widget="checkbox",
        modes=ALL_LAUNCH_MODES,
        default=False,
        help_text="It still falls asleep when you chose Sleep.",
    ),
    ConfigFieldSpec(
        name="warmup_on_load",
        label="Prepare after start",
        widget="checkbox",
        modes=ALL_LAUNCH_MODES,
        default=True,
        help_text="The first answer comes faster.",
    ),
    ConfigFieldSpec(
        name="speculative_wake",
        label="Wake up when an app looks at it",
        widget="checkbox",
        modes=ALL_LAUNCH_MODES,
        default=False,
        help_text="For models that sleep: ready sooner for the first request.",
    ),
    ConfigFieldSpec(
        name="auto_restart",
        label="Start again after a failure",
        widget="checkbox",
        modes=ALL_LAUNCH_MODES,
        default=False,
        help_text="When the model stops answering.",
    ),
    ConfigFieldSpec(
        name="auto_restart_max_retries",
        label="Tries after a failure",
        widget="number",
        modes=ALL_LAUNCH_MODES,
        default=3,
        min_value=1,
        max_value=20,
        help_text="Then it waits one hour.",
    ),
)

ADVANCED_WHITELIST: dict[str, frozenset[str]] = {
    "TEXT": frozenset({
        "adapter_path",
        "draft_model",
        "num_draft_tokens",
        "chat_template_args",
        "temp",
        "top_p",
        "top_k",
        "min_p",
        "repetition_penalty",
        "prompt_cache_size",
        "prompt_cache_bytes",
        "decode_concurrency",
        "prompt_concurrency",
        "prefill_step_size",
    }),
    "MULTIMODAL": frozenset({
        "adapter_path",
        "draft_model",
        "draft_kind",
        "draft_block_size",
        "kv_bits",
        "kv_quant_scheme",
        "kv_group_size",
        "enable_thinking",
        THINKING_BUDGET,
        "prompt_cache_bytes",
        "temp",
        "top_p",
        "top_k",
        "repetition_penalty",
    }),
    "EMBEDDING": frozenset(),
    "RERANKER": frozenset(),
    "IMAGE": frozenset({"quantize_override", LORAS}),
    "TTS": frozenset({"response_format", VOICES_PATH}),
    "STT": frozenset(),
}

TEXT_MTP_PREVIEW_KEYS = frozenset({"draft_kind", "draft_block_size"})
TEXT_KV_QUANT_KEYS = frozenset({"kv_bits", "kv_quant_scheme", "kv_group_size"})

AdvancedValueType = Literal["string", "int", "float", "bool", "object", "enum"]


@dataclass(frozen=True)
class AdvancedFieldSpec:
    """Lite JSON Schema rules for server_config.advanced keys."""

    value_type: AdvancedValueType
    modes: frozenset[str]
    choices: frozenset[str | int] = frozenset()
    min_value: int | float | None = None
    max_value: int | float | None = None


ADVANCED_FIELD_SPECS: dict[str, AdvancedFieldSpec] = {
    "draft_kind": AdvancedFieldSpec(
        value_type="enum",
        modes=frozenset({"MULTIMODAL"}),
        choices=frozenset({"dflash", "eagle3", "mtp"}),
    ),
    "draft_block_size": AdvancedFieldSpec(
        value_type="int",
        modes=frozenset({"MULTIMODAL"}),
        min_value=1,
        max_value=256,
    ),
    "num_draft_tokens": AdvancedFieldSpec(
        value_type="int",
        modes=frozenset({"TEXT"}),
        min_value=1,
        max_value=16,
    ),
    "kv_bits": AdvancedFieldSpec(
        value_type="int",
        modes=frozenset({"MULTIMODAL"}),
        choices=frozenset({4, 8}),
    ),
    "kv_group_size": AdvancedFieldSpec(
        value_type="int",
        modes=frozenset({"MULTIMODAL"}),
        min_value=1,
        max_value=128,
    ),
    "enable_thinking": AdvancedFieldSpec(
        value_type="bool",
        modes=frozenset({"MULTIMODAL"}),
    ),
    THINKING_BUDGET: AdvancedFieldSpec(
        value_type="int",
        modes=frozenset({"MULTIMODAL"}),
        min_value=1,
        max_value=32_768,
    ),
    "quantize_override": AdvancedFieldSpec(
        value_type="int",
        modes=frozenset({"IMAGE"}),
        choices=frozenset({4, 8, 16}),
    ),
    "response_format": AdvancedFieldSpec(
        value_type="enum",
        modes=frozenset({"TTS"}),
        choices=frozenset({"wav", "mp3", "opus", "flac", "pcm"}),
    ),
    "temp": AdvancedFieldSpec(
        value_type="float",
        modes=frozenset({"TEXT", "MULTIMODAL"}),
        min_value=0.0,
        max_value=2.0,
    ),
    "top_p": AdvancedFieldSpec(
        value_type="float",
        modes=frozenset({"TEXT", "MULTIMODAL"}),
        min_value=0.0,
        max_value=1.0,
    ),
    "top_k": AdvancedFieldSpec(
        value_type="int",
        modes=frozenset({"TEXT", "MULTIMODAL"}),
        min_value=0,
        max_value=200,
    ),
    "repetition_penalty": AdvancedFieldSpec(
        value_type="float",
        modes=frozenset({"TEXT", "MULTIMODAL"}),
        min_value=0.5,
        max_value=2.0,
    ),
    "min_p": AdvancedFieldSpec(
        value_type="float",
        modes=frozenset({"TEXT"}),
        min_value=0.0,
        max_value=1.0,
    ),
    "chat_template_args": AdvancedFieldSpec(
        value_type="object",
        modes=frozenset({"TEXT"}),
    ),
    "prompt_cache_size": AdvancedFieldSpec(
        value_type="int",
        modes=frozenset({"TEXT"}),
        min_value=1,
        max_value=128,
    ),
    "prompt_cache_bytes": AdvancedFieldSpec(
        value_type="int",
        modes=frozenset({"TEXT", "MULTIMODAL"}),
        min_value=1_000_000,
        max_value=64 * 1024**3,
    ),
    "decode_concurrency": AdvancedFieldSpec(
        value_type="int",
        modes=frozenset({"TEXT"}),
        min_value=1,
        max_value=256,
    ),
    "prompt_concurrency": AdvancedFieldSpec(
        value_type="int",
        modes=frozenset({"TEXT"}),
        min_value=1,
        max_value=64,
    ),
    "prefill_step_size": AdvancedFieldSpec(
        value_type="int",
        modes=frozenset({"TEXT"}),
        min_value=256,
        max_value=32768,
    ),
}


def text_mtp_preview_enabled() -> bool:
    """Gate TEXT MTP keys until mlx-lm ships --draft-kind (MLX-67)."""
    import os

    return os.environ.get("NADIR_TEXT_MTP_PREVIEW", "").strip() == "1"


def advanced_whitelist_for_mode(launch_mode: str) -> frozenset[str]:
    from orchestrator.mlx_lm_capabilities import text_kv_quantization_enabled

    allowed = set(ADVANCED_WHITELIST.get(launch_mode, frozenset()))
    if launch_mode == "TEXT" and text_mtp_preview_enabled():
        allowed.update(TEXT_MTP_PREVIEW_KEYS)
    if launch_mode == "TEXT" and text_kv_quantization_enabled():
        allowed.update(TEXT_KV_QUANT_KEYS)
    return frozenset(allowed)


def _validate_advanced_bool(key: str, value: Any, _spec: AdvancedFieldSpec) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).lower()
    if lowered in ("1", "true", "on", "yes"):
        return True
    if lowered in ("0", "false", "off", "no"):
        return False
    raise ValueError(f"advanced.{key}: must be a boolean.")


def _validate_advanced_enum(key: str, value: Any, spec: AdvancedFieldSpec) -> str:
    normalized = str(value).strip()
    if spec.choices and normalized not in {str(choice) for choice in spec.choices}:
        allowed = ", ".join(str(choice) for choice in sorted(spec.choices))
        raise ValueError(f"advanced.{key}: must be one of: {allowed}.")
    if not spec.choices:
        raise ValueError(f"advanced.{key}: invalid enum configuration.")
    return normalized


def _validate_advanced_int(key: str, value: Any, spec: AdvancedFieldSpec) -> int:
    number = int(value) if not isinstance(value, bool) else int(str(value))
    if spec.choices and number not in spec.choices:
        allowed = ", ".join(str(choice) for choice in sorted(spec.choices))
        raise ValueError(f"advanced.{key}: must be one of: {allowed}.")
    if spec.min_value is not None and number < spec.min_value:
        raise ValueError(f"advanced.{key}: minimum {spec.min_value}.")
    if spec.max_value is not None and number > spec.max_value:
        raise ValueError(f"advanced.{key}: maximum {spec.max_value}.")
    return number


def _validate_advanced_float(key: str, value: Any, spec: AdvancedFieldSpec) -> float:
    number = float(value)
    if spec.min_value is not None and number < spec.min_value:
        raise ValueError(f"advanced.{key}: minimum {spec.min_value}.")
    if spec.max_value is not None and number > spec.max_value:
        raise ValueError(f"advanced.{key}: maximum {spec.max_value}.")
    return number


def _validate_advanced_object(key: str, value: Any, _spec: AdvancedFieldSpec) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"advanced.{key}: must be a JSON object.")
    return value


def _validate_advanced_string(key: str, value: Any, _spec: AdvancedFieldSpec) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"advanced.{key}: must be a non-empty string.")
    return value.strip()


_ADVANCED_VALIDATORS: dict[str, Callable[[str, Any, AdvancedFieldSpec], Any]] = {
    "object": _validate_advanced_object,
    "bool": _validate_advanced_bool,
    "enum": _validate_advanced_enum,
    "int": _validate_advanced_int,
    "float": _validate_advanced_float,
}


def _validate_advanced_value(key: str, value: Any, launch_mode: str) -> Any:
    if key == LORAS:
        from orchestrator.model_utils import models_root_path

        read_loras(value, models_root_path())
        return value
    spec = ADVANCED_FIELD_SPECS.get(key)
    if spec is None:
        if isinstance(value, (str, int, float, bool, dict, list)):
            return value
        raise ValueError(f"advanced.{key}: unsupported value type.")

    applicable_modes = set(spec.modes)
    if text_mtp_preview_enabled() and key in TEXT_MTP_PREVIEW_KEYS:
        applicable_modes.add("TEXT")
    if key in TEXT_KV_QUANT_KEYS:
        from orchestrator.mlx_lm_capabilities import text_kv_quantization_enabled

        if text_kv_quantization_enabled():
            applicable_modes.add("TEXT")
    if launch_mode not in applicable_modes:
        return value

    validate = _ADVANCED_VALIDATORS.get(spec.value_type, _validate_advanced_string)
    return validate(key, value, spec)


ALL_FIELD_SPECS: tuple[ConfigFieldSpec, ...] = COMMON_FIELDS + MODE_FIELDS
# Shown in the form, and stored in the advanced part.
FIELDS_IN_ADVANCED: frozenset[str] = frozenset({*SAMPLING_OPTIONS, THINKING_BUDGET})
OPS_FIELD_NAMES: frozenset[str] = frozenset(field.name for field in OPS_FIELDS)


def _default_bind_host() -> str:
    from django.conf import settings

    return str(getattr(settings, "MLX_DEFAULT_SERVER_HOST", "127.0.0.1"))


def _merge_enable_thinking_into_advanced(
    launch_mode: str,
    advanced: dict[str, Any],
    enabled: bool,
) -> dict[str, Any]:
    """Map the UI checkbox to the advanced keys expected by mlx-lm / mlx-vlm."""
    merged = dict(advanced)
    if launch_mode == "MULTIMODAL":
        merged["enable_thinking"] = enabled
        return merged
    if launch_mode == "TEXT":
        template_args = dict(merged.get("chat_template_args") or {})
        template_args["enable_thinking"] = enabled
        merged["chat_template_args"] = template_args
    return merged


def read_enable_thinking_from_server_config(
    launch_mode: str,
    server_config: dict[str, Any] | None,
) -> bool:
    """Return the effective enable_thinking flag from stored server_config."""
    advanced = (server_config or {}).get("advanced") or {}
    if launch_mode == "MULTIMODAL":
        return bool(advanced.get("enable_thinking"))
    if launch_mode == "TEXT":
        template_args = advanced.get("chat_template_args")
        if isinstance(template_args, dict):
            return bool(template_args.get("enable_thinking"))
    return False


def get_fields_for_mode(
    launch_mode: str, model_name: str | None = None, added: tuple[str, ...] = ()
) -> list[ConfigFieldSpec]:
    return get_config_fields_for_mode(launch_mode, model_name, added) + get_ops_fields_for_mode(launch_mode)


def get_config_fields_for_mode(
    launch_mode: str, model_name: str | None = None, added: tuple[str, ...] = ()
) -> list[ConfigFieldSpec]:
    """Return user-facing config fields (excluding ops), those of the model when it is given.

    ``added``: the voices that the user added to the model.
    """
    fields = [
        field
        for field in ALL_FIELD_SPECS
        if launch_mode in field.modes and not field.advanced_only
    ]
    if launch_mode == "MULTIMODAL":
        return _fields_of_translation(fields, model_name)
    return fields_of_family(fields, launch_mode, model_name, added)


# A translation has nothing to invent, to think about or to remember.
_NOT_FOR_TRANSLATION = frozenset({
    *SAMPLING_OPTIONS, THINKING_BUDGET, "enable_thinking", "reasoning_effort", "prompt_cache", "summarize", "trust_remote_code",
})


def _fields_of_translation(fields: list[ConfigFieldSpec], model_name: str | None) -> list[ConfigFieldSpec]:
    """The languages of a model made to translate; the usual fields for the others."""
    languages = languages_of(model_name) if model_name else {}
    if not languages:
        return [field for field in fields if field.name not in (SOURCE_OPTION, TARGET_OPTION)]
    choices = (("", "Choose a language"), *menu_of(languages).items())
    return [
        replace(field, choices=choices) if field.name in (SOURCE_OPTION, TARGET_OPTION) else field
        for field in fields if field.name not in _NOT_FOR_TRANSLATION
    ]


def get_ops_fields_for_mode(launch_mode: str) -> list[ConfigFieldSpec]:
    return [field for field in OPS_FIELDS if launch_mode in field.modes]


def _merge_ops_config(
    launch_mode: str,
    raw_config: dict[str, Any],
    existing_ops: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ops = dict(existing_ops or {})
    for field in get_ops_fields_for_mode(launch_mode):
        if field.name in raw_config:
            ops[field.name] = _coerce_field_value(field, raw_config.pop(field.name))
            continue
        if field.name in ops:
            ops[field.name] = _coerce_field_value(field, ops[field.name])
            continue
        if field.default is not None:
            ops[field.name] = field.default
    return ops


def build_default_server_config(
    launch_mode: str,
    model_name: str | None = None,
    added: tuple[str, ...] = (),
) -> dict[str, Any]:
    config: dict[str, Any] = {"advanced": {}, "ops": {}}
    config["host"] = _default_bind_host()
    for field in get_config_fields_for_mode(launch_mode, model_name, added):
        if field.name == "host":
            continue
        if field.default is not None:
            config[field.name] = field.default
    for field in get_ops_fields_for_mode(launch_mode):
        if field.default is not None:
            config["ops"][field.name] = field.default
    if launch_mode == "TEXT":
        from orchestrator.prompt_cache import default_prompt_cache_settings

        config["advanced"].update(default_prompt_cache_settings())
    if model_name:
        config = apply_registry_server_defaults(launch_mode, model_name, config)
    return config


def _coerce_checkbox(raw_value: Any) -> bool:
    if isinstance(raw_value, bool):
        return raw_value
    return str(raw_value).lower() in ("1", "true", "on", "yes")


def _coerce_number(field: ConfigFieldSpec, raw_value: Any) -> int | float:
    if isinstance(raw_value, (int, float)):
        number = raw_value
    else:
        text = str(raw_value).strip()
        number = float(text) if "." in text else int(text)
    if field.min_value is not None and number < field.min_value:
        raise ValueError(f"{field.label}: minimum {field.min_value}.")
    if field.max_value is not None and number > field.max_value:
        raise ValueError(f"{field.label}: maximum {field.max_value}.")
    if field.step is None and isinstance(number, float):
        return int(number)
    return number


def _coerce_select(field: ConfigFieldSpec, raw_value: Any) -> str:
    value = str(raw_value).strip()
    allowed = {choice[0] for choice in field.choices}
    if value not in allowed:
        raise ValueError(f"{field.label}: invalid value '{value}'.")
    return value


def _coerce_required_text(field: ConfigFieldSpec, raw_value: Any) -> str:
    value = str(raw_value).strip()
    if not value:
        raise ValueError(f"{field.label} cannot be empty.")
    return value


def _coerce_field_value(field: ConfigFieldSpec, raw_value: Any) -> Any:
    if field.widget in ("checkbox", "on_off"):
        return _coerce_checkbox(raw_value)

    if field.widget == "number":
        return _coerce_number(field, raw_value)

    if field.widget == "select":
        return _coerce_select(field, raw_value)

    if field.widget == "resource":
        value = str(raw_value).strip()
        if not value:
            raise ValueError(f"{field.label} is required.")
        return value

    return _coerce_required_text(field, raw_value)


def _validate_advanced(launch_mode: str, advanced: Any) -> dict[str, Any]:
    if advanced is None:
        return {}
    if not isinstance(advanced, dict):
        raise ValueError("The advanced section must be a JSON object.")

    allowed = advanced_whitelist_for_mode(launch_mode)
    unknown = set(advanced.keys()) - allowed
    if unknown:
        labels = ", ".join(sorted(unknown))
        raise ValueError(f"Advanced keys not allowed for {launch_mode}: {labels}.")

    normalized: dict[str, Any] = {}
    for key, value in advanced.items():
        if value is None:
            continue
        normalized[key] = _validate_advanced_value(key, value, launch_mode)
    return normalized


def _given_field_values(
    launch_mode: str, raw: dict[str, Any], model_name: str, added: tuple[str, ...]
) -> dict[str, Any]:
    """The checked values of the fields that are not empty."""
    given: dict[str, Any] = {}
    for field in get_config_fields_for_mode(launch_mode, model_name, added):
        value = raw.get(field.name)
        empty = value is None or (isinstance(value, str) and not value.strip())
        if not empty and field.name not in ("gateway_aliases", "enable_thinking"):
            given[field.name] = _coerce_field_value(field, value)
    return given


def validate_and_normalize_server_config(
    launch_mode: str,
    raw_config: dict[str, Any] | None,
    model_name: str,
) -> dict[str, Any]:
    """Merge defaults, validate fields, and return a storable server_config dict."""
    raw = dict(raw_config or {})
    advanced_raw = raw.pop("advanced", None)
    enable_thinking = raw.pop("enable_thinking", None)
    existing_ops = raw.pop("ops", None)
    added = tuple(personal_voices(model_name, {"advanced": advanced_raw})) if launch_mode == "TTS" else ()
    normalized = build_default_server_config(launch_mode, model_name, added)
    # Kept in the advanced part only: here, its default would win at the next check.
    normalized.pop("enable_thinking", None)
    given = _given_field_values(launch_mode, raw, model_name, added)
    # The advanced part keeps these settings: a form and the JSON give the same result.
    in_advanced = {name: given.pop(name) for name in FIELDS_IN_ADVANCED & given.keys()}
    normalized.update(given)

    normalized["ops"] = _merge_ops_config(launch_mode, raw, existing_ops)

    if not normalized.get("model_id"):
        normalized["model_id"] = model_name
    else:
        normalized["model_id"] = normalize_gateway_alias(str(normalized["model_id"]))
    validate_gateway_alias_format(str(normalized["model_id"]))
    normalized["gateway_aliases"] = normalize_gateway_aliases_list(
        raw.get("gateway_aliases"),
        primary_alias=str(normalized["model_id"]),
    )

    # Kept for every kind of model: a change of kind and back must not leave a model without its rules.
    if raw.get("protection"):
        normalized["protection"] = checked_names(raw["protection"])
    if raw.get("specialized") and launch_mode in CHAT_MODES:
        normalized["specialized"] = checked_specialized(
            raw["specialized"], [str(normalized["model_id"]), *normalized["gateway_aliases"]]
        )

    advanced_payload: dict[str, Any] = dict(advanced_raw) if isinstance(advanced_raw, dict) else {}
    advanced_payload.update(in_advanced)
    if enable_thinking is not None:
        advanced_payload = _merge_enable_thinking_into_advanced(
            launch_mode,
            advanced_payload,
            _coerce_checkbox(enable_thinking),
        )

    normalized["advanced"] = _validate_advanced(launch_mode, advanced_payload)
    validate_mtp_draft_advanced(launch_mode, normalized["advanced"])
    return normalized


def parse_server_config_from_post(
    post_data: dict[str, Any],
    launch_mode: str,
    model_name: str,
) -> dict[str, Any]:
    """Build server_config from HTML form fields (config_<name> + config_advanced)."""
    raw = _raw_config(post_data, get_fields_for_mode(launch_mode, model_name))
    return validate_and_normalize_server_config(launch_mode, raw, model_name)


def config_for_another_mac(post_data: Mapping[str, Any], launch_mode: str) -> dict[str, Any]:
    """The form as it is: the Mac that has the files checks it (MLX-242)."""
    return _raw_config(post_data, [
        field for field in (*ALL_FIELD_SPECS, *OPS_FIELDS) if launch_mode in field.modes and not field.advanced_only
    ])


def _raw_config(post_data: Mapping[str, Any], fields: Iterable[ConfigFieldSpec]) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    for field in fields:
        form_key = f"config_{field.name}"
        if field.widget == "checkbox":
            raw[field.name] = form_key in post_data
            continue
        if field.widget == "on_off":
            raw[field.name] = _coerce_checkbox(post_data.get(form_key))
            continue
        if form_key not in post_data:
            continue
        value = post_data.get(form_key)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        raw[field.name] = value

    advanced_text = (post_data.get("config_advanced") or "").strip()
    if advanced_text:
        try:
            raw["advanced"] = json.loads(advanced_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid advanced JSON: {exc}") from exc
    return raw


def resolve_server_config_from_request(
    post_data: dict[str, Any],
    launch_mode: str,
    model_name: str,
) -> dict[str, Any]:
    """Use explicit JSON payload (restart) or structured form fields (create)."""
    raw_json = (post_data.get("server_config_json") or "").strip()
    if raw_json:
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid server configuration: {exc}") from exc
        return validate_and_normalize_server_config(launch_mode, payload, model_name)
    return parse_server_config_from_post(post_data, launch_mode, model_name)


def _field_for_ui(field: ConfigFieldSpec) -> dict[str, Any]:
    is_host = field.name == "host" and field.default is None
    return {
        "name": field.name,
        "label": field.label,
        "widget": field.widget,
        "default": _default_bind_host() if is_host else field.default,
        "placeholder": field.placeholder,
        "help_text": field.help_text,
        "choices": [{"value": v, "label": lbl} for v, lbl in field.choices],
        "min": field.min_value,
        "max": field.max_value,
        "step": field.step,
        "section": "ops" if field.name in OPS_FIELD_NAMES else "config",
    }


def config_fields_for_ui_json() -> str:
    """Serialize field metadata for client-side form rendering."""
    return json.dumps(
        {mode: [_field_for_ui(field) for field in get_fields_for_mode(mode)] for mode in ALL_LAUNCH_MODES}
    )


def own_fields_for_ui(
    model_names: list[str], added: Mapping[str, tuple[str, ...]] | None = None
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Fields of the models whose options are not those of their kind, by kind and by name: sound and translation.

    ``added``: the voices that the user added to each model.
    """
    own: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for mode in ("MULTIMODAL", "TTS", "STT"):
        usual = get_fields_for_mode(mode)
        fields = {name: get_fields_for_mode(mode, name, (added or {}).get(name, ())) for name in model_names}
        own[mode] = {
            name: [_field_for_ui(field) for field in rows] for name, rows in fields.items() if rows != usual
        }
    return own


def advanced_keys_for_ui_json() -> str:
    return json.dumps(
        {mode: sorted(advanced_whitelist_for_mode(mode)) for mode in ALL_LAUNCH_MODES},
    )


def advanced_schema_for_ui_json() -> str:
    """Versioned lite schema for Advanced JSON editor hints (MLX-87)."""
    payload: dict[str, dict[str, Any]] = {}
    for key, spec in ADVANCED_FIELD_SPECS.items():
        entry: dict[str, Any] = {
            "type": spec.value_type,
            "modes": sorted(spec.modes),
        }
        if text_mtp_preview_enabled() and key in TEXT_MTP_PREVIEW_KEYS:
            entry["modes"] = sorted(set(entry["modes"]) | {"TEXT"})
        if key in TEXT_KV_QUANT_KEYS:
            from orchestrator.mlx_lm_capabilities import text_kv_quantization_enabled

            if text_kv_quantization_enabled():
                entry["modes"] = sorted(set(entry["modes"]) | {"TEXT"})
        if spec.choices:
            entry["choices"] = sorted(spec.choices)
        if spec.min_value is not None:
            entry["min"] = spec.min_value
        if spec.max_value is not None:
            entry["max"] = spec.max_value
        payload[key] = entry
    return json.dumps({"version": 1, "fields": payload})
