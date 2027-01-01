"""Read-only selectors for orchestrator UI pages."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Literal
from urllib.parse import urlencode

from django.db.models import Count

from orchestrator.audio_models import read_config, refusal as audio_refusal
from orchestrator.model_registry import (
    get_registry_family,
    load_model_registry,
    resolve_model_registry_profile,
    resolve_registry_family,
)
from orchestrator.model_utils import (
    get_model_capabilities,
    get_model_folder_size_bytes,
    get_model_path,
    get_model_type,
    model_reads_images,
    writes_text_only,
    supports_rerank_mode,
)
from orchestrator.models import InferenceInstance, ModelDownload
from orchestrator.oq_format import oq_bits, oq_level, oqh_refusal
from orchestrator.registry_builder import infer_family_id
from orchestrator.huggingface_client import huggingface_get
from orchestrator.model_support import CANNOT_RANK, hub_config, hub_support, installed_support, remember_configs
from orchestrator.security_utils import sanitize_hf_search_query, validate_huggingface_api_url
from orchestrator.mac_model_fit import (
    MacHardwareProfile,
    enrich_hf_model_mac_fit,
    load_mac_hardware_profile,
)
from orchestrator.server_types import SERVER_TYPES
from orchestrator.translation import TRANSLATION, languages_of, looks_like_translation

InstalledSort = Literal[
    "name_asc",
    "name_desc",
    "size_asc",
    "size_desc",
    "mac_recommended",
]

HF_FETCH_LIMIT_DEFAULT = 24
HF_FETCH_LIMIT_FILTERED = 100
MLX_COMMUNITY_AUTHOR = "mlx-community"

# HF ``expand`` replaces the default field set — request every field we use.
HF_HUB_MODEL_EXPAND_FIELDS: tuple[str, ...] = (
    "safetensors",
    "tags",
    "pipeline_tag",
    "likes",
    "downloads",
    "library_name",
    "config",
    "siblings",
)

SORT_OPTIONS_INSTALLED: tuple[tuple[str, str], ...] = (
    ("name_asc", "Name A to Z"),
    ("name_desc", "Name Z to A"),
    ("size_desc", "Largest first"),
    ("size_asc", "Smallest first"),
)

SORT_OPTIONS_HUB: tuple[tuple[str, str], ...] = (
    ("mac_recommended", "Best for this Mac"),
    *SORT_OPTIONS_INSTALLED,
)

# Back-compat alias (hub includes Mac-fit sort).
SORT_OPTIONS = SORT_OPTIONS_HUB

CAPABILITY_FILTER_IDS: frozenset[str] = frozenset({TRANSLATION, *(server_type["id"] for server_type in SERVER_TYPES)})
CAPABILITY_TO_KEY: dict[str, str] = {
    server_type["id"]: server_type["capability"] for server_type in SERVER_TYPES
}

LAUNCH_MODE_CAPABILITY_KEYS: dict[str, str] = {
    "TEXT": "supports_text",
    "MULTIMODAL": "supports_multimodal",
    "EMBEDDING": "supports_embedding",
    "RERANKER": "supports_rerank",
    "IMAGE": "supports_image",
    "TTS": "supports_tts",
    "STT": "supports_stt",
}


def _empty_capability_flags() -> dict[str, bool]:
    return dict.fromkeys(LAUNCH_MODE_CAPABILITY_KEYS.values(), False)


def launch_modes_to_capabilities(launch_modes: list[str]) -> dict[str, bool]:
    """Map registry launch modes to UI capability flags."""
    capabilities = _empty_capability_flags()
    for mode in launch_modes:
        capability_key = LAUNCH_MODE_CAPABILITY_KEYS.get(mode)
        if capability_key:
            capabilities[capability_key] = True
    return capabilities


def infer_hf_model_capabilities(
    folder_name: str,
    *,
    pipeline_tag: str = "",
    tags: list[str] | None = None,
) -> dict[str, bool]:
    """Infer launch capabilities for a Hugging Face repo from registry and metadata."""
    registry = load_model_registry()
    patterns = registry.get("patterns") or []

    family_id = resolve_registry_family(folder_name) or infer_family_id(
        folder_name,
        pipeline_tag,
        patterns,
    )

    launch_modes: list[str] = []
    if family_id:
        family = get_registry_family(family_id)
        if family:
            launch_modes = list(family.get("launch_modes") or [])

    if not launch_modes:
        launch_modes = _heuristic_launch_modes(folder_name, pipeline_tag, tags)
    elif pipeline_tag == "image-text-to-text" and "MULTIMODAL" not in launch_modes:
        # A vision model named like a text family (Qwen3-VL).
        launch_modes.append("MULTIMODAL")

    return launch_modes_to_capabilities(launch_modes)


def _heuristic_launch_modes(
    folder_name: str,
    pipeline_tag: str,
    tags: list[str] | None,
) -> list[str]:
    """Fallback capability inference when the registry has no match."""
    lowered = folder_name.lower()
    pipeline = (pipeline_tag or "").lower()

    audio_modes = _heuristic_audio_modes(lowered, pipeline)
    if audio_modes:
        return audio_modes

    ranking_modes = _heuristic_ranking_modes(lowered, pipeline)
    if ranking_modes:
        return ranking_modes

    if _heuristic_multimodal_match(lowered, pipeline, tags):
        return ["MULTIMODAL"]

    return ["TEXT"]


def _heuristic_audio_modes(lowered: str, pipeline: str) -> list[str] | None:
    if "kokoro" in lowered or pipeline == "text-to-speech":
        return ["TTS"]
    if "whisper" in lowered or "parakeet" in lowered or pipeline == "automatic-speech-recognition":
        return ["STT"]
    return None


def _heuristic_ranking_modes(lowered: str, pipeline: str) -> list[str] | None:
    if "reranker" in lowered or pipeline == "text-ranking":
        return ["RERANKER"]
    if "embedding" in lowered or pipeline == "feature-extraction":
        return ["EMBEDDING"]
    if "flux" in lowered or "schnell" in lowered or pipeline == "text-to-image":
        return ["IMAGE"]
    return None


def _heuristic_multimodal_match(
    lowered: str,
    pipeline: str,
    tags: list[str] | None,
) -> bool:
    if pipeline in {"image-text-to-text", "any-to-any"}:
        return True
    if "gemma-4" in lowered or "gemma-3" in lowered:
        return True
    tag_tokens = {str(tag).lower() for tag in (tags or [])}
    return bool(tag_tokens & {"image-text-to-text", "any-to-any"})


def _extract_param_size(name: str) -> float | None:
    """Total parameter size in billions from a model folder/repo name."""
    param_match = re.search(r"(\d+(?:\.\d+)?)[Bb]", name)
    return float(param_match.group(1)) if param_match else None


def _param_size_from_hf_payload(model_data: dict[str, Any], name: str) -> float | None:
    """Prefer HF ``safetensors.total`` (exact param count); fall back to name regex."""
    safetensors = model_data.get("safetensors")
    if isinstance(safetensors, dict):
        raw_total = safetensors.get("total")
        try:
            total = int(raw_total)
        except (TypeError, ValueError):
            total = 0
        if total > 0:
            return total / 1_000_000_000.0
    return _extract_param_size(name)


def _extract_quantization_bits(name: str) -> float:
    if bits := oq_bits(name):
        return bits

    quant_match = re.search(r"(\d+)bit", name)
    if quant_match:
        return int(quant_match.group(1))

    lowered = name.lower()
    if "fp16" in lowered or "f16" in lowered:
        return 16
    if "fp32" in lowered:
        return 32
    if "q4" in lowered:
        return 4
    if "q8" in lowered:
        return 8
    return 16


def _detect_use_case(name: str, tags: list[str] | None) -> str:
    is_chat = "instruct" in name.lower() or "chat" in name.lower() or "it" in name.lower().split("-")
    if tags:
        is_chat = is_chat or any(tag.lower() in ["conversational", "text-generation"] for tag in tags)
    return "Chat / Instruct" if is_chat else "Text Generation"


def _estimate_ram_gb(param_size: float | None, bits: float) -> str:
    if param_size is None:
        return "Unknown"
    ram_est = param_size * (bits / 8.0) * 1.2
    return f"{ram_est:.1f} GB"


def _estimate_model_size_bytes(param_size: float | None, bits: float) -> int:
    if param_size is None:
        return 0
    return int(param_size * 1_000_000_000 * (bits / 8.0))


def _written_size(model_data: dict[str, Any]) -> int:
    """The size of the files, when Hugging Face gives it: a name can promise a smaller one."""
    safetensors = model_data.get("safetensors")
    size = safetensors.get("totalFileSize") if isinstance(safetensors, dict) else None
    return size if isinstance(size, int) else 0


def _format_param_size_label(param_size: float | None) -> str:
    if param_size is None:
        return "Unknown"
    if abs(param_size - round(param_size)) < 1e-6:
        return f"{int(round(param_size))}B"
    return f"{param_size:.1f}B"


def parse_hf_model_from_api(
    model_data: dict[str, Any],
    download_records: dict[str, ModelDownload],
    *,
    profile=None,
) -> dict[str, Any]:
    """Build a UI-ready Hugging Face model dict from the HF API payload."""
    repo_id = str(model_data.get("id") or "").strip()
    name = repo_id.split("/")[-1]
    tags = model_data.get("tags") or []
    pipeline_tag = str(model_data.get("pipeline_tag") or "")

    param_size = _param_size_from_hf_payload(model_data, name)
    bits = _extract_quantization_bits(name)
    estimated_size_bytes = _written_size(model_data) or _estimate_model_size_bytes(param_size, bits)

    parsed: dict[str, Any] = {
        "repo_id": repo_id,
        "name": name,
        "author": repo_id.split("/")[0],
        "is_mlx": _is_mlx_repo(repo_id, tags, str(model_data.get("library_name") or "")),
        "param_size": _format_param_size_label(param_size),
        "param_size_b": param_size,
        "bits": oq_level(name) or f"{bits}bit",
        "quant_bits": bits,
        "use_case": _detect_use_case(name, tags),
        "ram_est": _estimate_ram_gb(param_size, bits),
        "estimated_size_bytes": estimated_size_bytes,
        "disk_size_bytes": estimated_size_bytes,
        "downloads": model_data.get("downloads", 0),
        "likes": model_data.get("likes", 0),
        **infer_hf_model_capabilities(name, pipeline_tag=pipeline_tag, tags=tags),
    }
    enrich_hf_model_mac_fit(parsed, profile=profile)
    remember_configs([{**model_data, "id": repo_id}])
    parsed["config"] = hub_config(repo_id)
    parsed["reads_images"] = not (pipeline_tag == "text-generation" and writes_text_only(parsed["config"]))
    parsed["translates"] = looks_like_translation(name)
    parsed["support"] = hub_support(name, main_mode(parsed), parsed["config"], is_mlx=parsed["is_mlx"])

    download_record = download_records.get(repo_id)
    if download_record:
        parsed["download_status"] = download_record.status
        parsed["error_message"] = download_record.error_message
    else:
        parsed["download_status"] = "NOT_STARTED"
        parsed["error_message"] = ""

    return parsed


def _is_mlx_repo(repo_id: str, tags: list[str], library_name: str) -> bool:
    """Return True when the publisher is mlx-community or the repo is tagged MLX."""
    if repo_id.split("/")[0] == MLX_COMMUNITY_AUTHOR:
        return True
    return "mlx" in {str(tag).lower() for tag in tags} or library_name.lower() == "mlx"


def _request_hf_models(query: str, limit: int, scope: dict[str, str]) -> list[dict[str, Any]]:
    """Run one Hugging Face model search, most downloaded first."""
    params: dict[str, Any] = {
        "sort": "downloads",
        "direction": "-1",
        "limit": limit,
        "expand": list(HF_HUB_MODEL_EXPAND_FIELDS),
        **scope,
    }
    if query:
        params["search"] = query

    api_url = validate_huggingface_api_url("https://huggingface.co/api/models")
    response = huggingface_get(api_url, params=params, timeout=8)
    response.raise_for_status()
    return response.json()


def fetch_hf_models(
    query: str = "",
    *,
    limit: int = HF_FETCH_LIMIT_DEFAULT,
    mlx_community: bool = False,
    profile: MacHardwareProfile | None = None,
) -> list[dict[str, Any]]:
    """Search Hugging Face models, optionally limited to mlx-community.

    A text search covers every publisher and format. MLX repos are requested
    separately so that more downloaded formats (GGUF…) cannot push them out of
    the page. Without text, only MLX-tagged repos are listed.
    """
    safe_query = sanitize_hf_search_query(query)
    if mlx_community:
        scopes: list[dict[str, str]] = [{"author": MLX_COMMUNITY_AUTHOR}]
    elif safe_query:
        scopes = [{"filter": "mlx"}, {}]
    else:
        scopes = [{"filter": "mlx"}]

    payload_by_repo: dict[str, dict[str, Any]] = {}
    for scope in scopes:
        for item in _request_hf_models(safe_query, limit, scope):
            repo_id = str(item.get("id") or "").strip()
            if repo_id:
                payload_by_repo.setdefault(repo_id, item)

    download_records = {
        record.repo_id: record
        for record in ModelDownload.objects.filter(repo_id__in=list(payload_by_repo))
    }
    profile = profile or load_mac_hardware_profile()
    return [
        parse_hf_model_from_api(model_data, download_records, profile=profile)
        for model_data in payload_by_repo.values()
    ]


def mlx_models_first(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Move MLX repos ahead of other formats, keeping the current order otherwise."""
    return sorted(models, key=lambda model: not model.get("is_mlx"))


def _model_size_bytes(model: dict[str, Any]) -> int:
    return int(model.get("disk_size_bytes") or model.get("estimated_size_bytes") or 0)


def has_words(text: str, query: str) -> bool:
    """Whether the text has every word of the search, in any order: "qwen flash" finds Qwen3.8-Flash (MLX-267)."""
    text = text.lower()
    return all(word in text for word in re.split(r"[\s_-]+", query.lower()))


def _model_search_text(model: dict[str, Any]) -> str:
    parts = [model.get("name", ""), model.get("repo_id", ""), *model.get("names", ())]
    return " ".join(str(part) for part in parts if part)


def list_installed_models() -> list[dict[str, Any]]:
    """Return downloaded models enriched with capability flags."""
    from orchestrator.server_manager import get_downloaded_models

    instance_counts = {
        row["model_name"]: row["count"]
        for row in InferenceInstance.objects.values("model_name").annotate(count=Count("id"))
    }

    models = []
    for model_name in get_downloaded_models():
        disk_size_bytes = get_model_folder_size_bytes(model_name)
        capabilities = get_model_capabilities(model_name)
        is_audio = capabilities["supports_tts"] or capabilities["supports_stt"]
        refusal = audio_refusal(get_model_path(model_name)) if is_audio else ""
        if capabilities["supports_rerank"] and not supports_rerank_mode(get_model_path(model_name)):
            refusal = CANNOT_RANK
        refusal = oqh_refusal(model_name, read_config(get_model_path(model_name))) or refusal
        can_run = any(capabilities.values()) and not refusal
        models.append(
            {
                "name": model_name,
                "instance_count": instance_counts.get(model_name, 0),
                "disk_size_bytes": disk_size_bytes,
                "disk_size_label": format_disk_size(disk_size_bytes),
                "oq_level": oq_level(model_name),
                **capabilities,
                "has_launch_mode": can_run,
                "refusal": refusal,
                "reads_images": model_reads_images(model_name),
                "translates": bool(languages_of(model_name)),
                "support": installed_support(model_name, main_mode(capabilities), can_run=can_run),
                "model_type": get_model_type(get_model_path(model_name)) or "",
                "registry": resolve_model_registry_profile(
                    model_name,
                    _primary_launch_mode(model_name),
                ),
            }
        )
    return models


def parse_installed_models_query(
    params: dict[str, Any],
) -> tuple[str, str, str, bool]:
    """Parse q, cap, sort, and fits_mac query params for the models tabs."""
    query = str(params.get("q") or "").strip()
    capability = str(params.get("cap") or "").strip().upper()
    if capability and capability not in CAPABILITY_FILTER_IDS:
        capability = ""

    sort = str(params.get("sort") or "name_asc").strip().lower()
    valid_sorts = {option[0] for option in SORT_OPTIONS}
    if sort not in valid_sorts:
        sort = "name_asc"

    fits_mac = str(params.get("fits_mac") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    return query, capability, sort, fits_mac


def parse_mlx_community_param(params: Mapping[str, Any]) -> bool:
    """Return True when the hub search is limited to mlx-community."""
    return str(params.get("mlx_community") or "").strip().lower() in {"1", "true", "yes", "on"}


def shown_mode(launch_mode: str, *, reads_images: bool, translates: bool = False) -> str:
    """The kind of a model for the user: the engine that Nadir chose for a text model is not its concern."""
    if translates and launch_mode == "MULTIMODAL":
        return TRANSLATION
    return "TEXT" if launch_mode == "MULTIMODAL" and not reads_images else launch_mode


def _is_of_kind(model: dict[str, Any], kind: str) -> bool:
    reads_images, translates = model.get("reads_images", True), model.get("translates", False)
    return any(
        model.get(key) and shown_mode(mode, reads_images=reads_images, translates=translates) == kind
        for mode, key in CAPABILITY_TO_KEY.items()
    )


def filter_installed_models(
    models: list[dict[str, Any]],
    *,
    query: str = "",
    capability: str = "",
    fits_mac: bool = False,
) -> list[dict[str, Any]]:
    """Filter models by folder/repo name and capability."""
    filtered = models
    if query:
        filtered = [model for model in filtered if has_words(_model_search_text(model), query)]

    if capability:
        filtered = [model for model in filtered if _is_of_kind(model, capability)]

    if fits_mac:
        filtered = [
            model
            for model in filtered
            if model.get("mac_fit_tier") in {"comfortable", "tight"}
        ]

    return filtered


def sort_installed_models(
    models: list[dict[str, Any]],
    sort: str = "name_asc",
) -> list[dict[str, Any]]:
    """Sort models by name or estimated/disk size."""
    if sort == "name_desc":
        return sorted(models, key=lambda model: model["name"].lower(), reverse=True)
    if sort == "size_desc":
        return sorted(
            models,
            key=lambda model: (_model_size_bytes(model), model["name"].lower()),
            reverse=True,
        )
    if sort == "size_asc":
        return sorted(
            models,
            key=lambda model: (_model_size_bytes(model), model["name"].lower()),
        )
    if sort == "mac_recommended":
        return sorted(
            models,
            key=lambda model: (
                -int(model.get("interactive_recommendation_score") or 0),
                -int(model.get("downloads") or 0),
                model["name"].lower(),
            ),
        )
    return sorted(models, key=lambda model: model["name"].lower())


def apply_installed_models_filters(
    models: list[dict[str, Any]],
    *,
    query: str = "",
    capability: str = "",
    sort: str = "name_asc",
    fits_mac: bool = False,
) -> list[dict[str, Any]]:
    """Filter then sort the installed models list."""
    filtered = filter_installed_models(
        models,
        query=query,
        capability=capability,
        fits_mac=fits_mac,
    )
    return sort_installed_models(filtered, sort)


def build_installed_models_query(
    *,
    query: str = "",
    capability: str = "",
    sort: str = "name_asc",
    **overrides: str,
) -> str:
    """Build a query string for the installed models tab."""
    return build_models_tab_query(
        "installed",
        query=query,
        capability=capability,
        sort=sort,
        **overrides,
    )


def build_models_tab_query(
    tab: str,
    *,
    query: str = "",
    capability: str = "",
    sort: str = "name_asc",
    fits_mac: bool = False,
    **overrides: str,
) -> str:
    """Build a query string for a models page tab."""
    params: dict[str, str] = {"tab": tab}
    if query:
        params["q"] = query
    if capability:
        params["cap"] = capability
    if sort and sort != "name_asc":
        params["sort"] = sort
    if fits_mac:
        params["fits_mac"] = "1"
    params.update({key: value for key, value in overrides.items() if value})
    return urlencode(params)


def hf_fetch_limit_for_filters(
    query: str,
    capability: str,
    sort: str,
    *,
    fits_mac: bool = False,
) -> int:
    """Use a larger HF page size when local filters are active."""
    if query or capability or sort != "name_asc" or fits_mac:
        return HF_FETCH_LIMIT_FILTERED
    return HF_FETCH_LIMIT_DEFAULT


def format_disk_size(size_bytes: int) -> str:
    """Human-readable disk size for UI display."""
    if size_bytes <= 0:
        return "0 B"
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(size_bytes)
    unit_index = 0
    while size >= 1024 and unit_index < len(units) - 1:
        size /= 1024
        unit_index += 1
    if unit_index == 0:
        return f"{int(size)} {units[unit_index]}"
    return f"{size:.1f} {units[unit_index]}"


# First match wins: a model can have several capabilities.
_LAUNCH_MODE_BY_CAPABILITY = (
    ("supports_image", "IMAGE"),
    ("supports_tts", "TTS"),
    ("supports_stt", "STT"),
    ("supports_rerank", "RERANKER"),
    ("supports_multimodal", "MULTIMODAL"),
    ("supports_embedding", "EMBEDDING"),
)


def _primary_launch_mode(model_name: str) -> str:
    return main_mode(get_model_capabilities(model_name))


def main_mode(caps: Mapping[str, Any]) -> str:
    """The kind of server that suits these capabilities best."""
    for capability, launch_mode in _LAUNCH_MODE_BY_CAPABILITY:
        if caps.get(capability):
            return launch_mode
    return "TEXT"


def build_models_by_server_type(installed_models: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Map each server type to compatible local model folder names."""
    mapping: dict[str, list[str]] = {}
    for server_type in SERVER_TYPES:
        capability_key = server_type["capability"]
        mapping[server_type["id"]] = sorted(
            model["name"]
            for model in installed_models
            if model.get(capability_key)
        )
    return mapping
