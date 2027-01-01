"""What the Discover page shows for the models of Hugging Face."""

from __future__ import annotations

from typing import Any

from orchestrator.mac_model_fit import MacHardwareProfile, hub_mac_profile_summary
from orchestrator.model_rows import kind_choices, model_kind, model_modes
from orchestrator.model_support import LABELS, NOT_SUPPORTED, asks_for_recording, not_supported_reason
from orchestrator.oq_format import oq_level
from orchestrator.ui_selectors import SORT_OPTIONS_HUB, format_disk_size, main_mode

DEFAULT_SORT = "mac_recommended"


def discover_context(models: list[dict[str, Any]], where: str = "this Mac", profile: MacHardwareProfile | None = None) -> dict[str, Any]:
    """``where``: the Mac that would have these models, with its profile when it is another one."""
    for model in models:
        model["mac_fit_label"] = model["mac_fit_label"].replace("this Mac", where)
    return {
        "cards": [_card(model, where) for model in models],
        "where": where,
        "mac_summary": hub_mac_profile_summary(profile),
        "sort_options": SORT_OPTIONS_HUB,
        "kind_choices": kind_choices(),
    }


def _card(model: dict[str, Any], where: str) -> dict[str, Any]:
    size = int(model["disk_size_bytes"])
    size_label = format_disk_size(size) if size else ""
    note, is_warning = _note(model)
    is_refused = model["support"] == NOT_SUPPORTED
    return {
        **model_kind(main_mode(model), **_traits(model)),
        "repo_id": model["repo_id"],
        "name": model["name"],
        "author": model["author"],
        "is_mlx": model["is_mlx"],
        "status": model["download_status"],
        "error": model["error_message"],
        "size": size_label,
        "note": " · ".join(part for part in (note, size_label) if part),
        "is_warning": is_warning,
        "facts": _facts(model, size_label, where),
        "support": LABELS[model["support"]],
        "refusal": not_supported_reason(model["name"], model["config"], main_mode(model)) if is_refused else "",
        "can_get": model["download_status"] in ("NOT_STARTED", "FAILED") and not is_refused,
    }


def _traits(model: dict[str, Any]) -> dict[str, bool]:
    return {"reads_images": model["reads_images"], "translates": model["translates"]}


def _note(model: dict[str, Any]) -> tuple[str, bool]:
    """The one thing to know before a download, and whether it is a warning."""
    if model["download_status"] == "FAILED":
        return "Download stopped: see why", True
    if not model["is_mlx"]:
        return "Not made for MLX", True
    if model["supports_tts"] and asks_for_recording(model["name"], model["config"]):
        return "Needs a recording of a voice", False
    return model["mac_fit_label"], model["mac_fit_tier"] in ("tight", "too_large")


def _facts(model: dict[str, Any], size_label: str, where: str) -> list[tuple[str, str]]:
    kinds = [model_kind(mode, **_traits(model))["kind"] for mode in model_modes(model)]
    memory = model["mac_fit_footprint_label"] if model["mac_footprint_bytes"] else ""
    facts = (
        (f"{where[0].upper()}{where[1:]}", model["mac_fit_label"] or "Unknown"),
        ("Memory needed", f"About {memory}" if memory else "Unknown"),
        ("Download", f"About {size_label}" if size_label else "Unknown"),
        ("Support", LABELS[model["support"]]),
        ("Can be used as", ", ".join(dict.fromkeys(kinds))),
        ("Good for", model["use_case"] if model.get("supports_text") else ""),
        ("Parameters", model["param_size"]),
        ("Compression", oq_level(model["name"]) or f"{model['quant_bits']}-bit" if model["quant_bits"] < 16 else "None"),
        ("Several experts (MoE)", "Yes" if model["is_moe"] else "No"),
        ("Downloads", f"{model['downloads']:,}"),
        ("Likes", f"{model['likes']:,}"),
    )
    return [(label, value) for label, value in facts if value]
