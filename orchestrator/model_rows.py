"""Rows of the Models page: one per server, and one per installed model that has none."""

from __future__ import annotations

import hashlib
import json
from contextlib import suppress
from pathlib import Path
from typing import Any, Iterable

from orchestrator.gateway_aliases import instance_gateway_aliases
from orchestrator.gpu_memory import gpu_limit_bytes, held_for_others, running_bytes, start_warning
from orchestrator.instance_locks import is_slot_lock_held_elsewhere
from orchestrator.lifecycle_selectors import enrich_instance_lifecycle_ui
from orchestrator.mac_model_fit import load_mac_hardware_profile
from orchestrator.memory_choice import AUTOMATIC, ECONOMY, PERFORMANCE, memory_choice, model_tables, with_memory_choice
from orchestrator.memory_pressure import estimate_instance_footprint_bytes, host_available_bytes, part_here
from orchestrator.model_check import check_summary, checks_stamp, read_checks
from orchestrator.model_support import LABELS as SUPPORT_LABELS
from orchestrator.model_utils import resolve_log_file_path
from orchestrator.models import InferenceInstance, MacLink, ModelDownload
from orchestrator.mtp_advice import advice_for
from orchestrator.playground import can_try
from orchestrator.server_types import SERVER_TYPES
from orchestrator.start_failure import Failure, explain
from orchestrator.translation import TRANSLATION
from orchestrator.ui_selectors import (
    LAUNCH_MODE_CAPABILITY_KEYS,
    apply_installed_models_filters,
    format_disk_size,
    main_mode,
    shown_mode,
)

# Plain names of what a model does: (kind, use).
KINDS: dict[str, tuple[str, str]] = {
    "TEXT": ("Text", "Chat and writing"),
    "MULTIMODAL": ("Vision", "Chat with images"),
    TRANSLATION: ("Translation", "Translate texts and images"),
    "EMBEDDING": ("Embedding", "Search in documents"),
    "RERANKER": ("Ranking", "Sort search results"),
    "IMAGE": ("Images", "Create images"),
    "TTS": ("Voice", "Text to speech"),
    "STT": ("Transcription", "Speech to text"),
}
_API_PATHS = {TRANSLATION: "/v1/chat/completions", **{server_type["id"]: server_type["api_hint"] for server_type in SERVER_TYPES}}
STATES = {
    "ready": ("Running", "ready"),
    "running": ("Running", "ready"),
    "waking": ("Starting…", "busy"),
    "loading": ("Starting…", "busy"),
    "sleeping": ("Asleep", "asleep"),
    "stopped": ("Stopped", "stopped"),
    "failed": ("Did not start", "failed"),
}
_GB = 1024**3
_LARGE = 0.5  # A model that takes more than this part of the memory may not fit next to another one.


def kind_choices() -> list[tuple[str, str]]:
    return [(mode, kind) for mode, (kind, _use) in KINDS.items()]


def model_kind(mode: str, *, reads_images: bool = True, translates: bool = False) -> dict[str, str]:
    """Plain name, icon and colour of a kind of model."""
    shown = shown_mode(mode, reads_images=reads_images, translates=translates)
    kind, use = KINDS.get(shown, KINDS["TEXT"])
    if shown == TRANSLATION and not reads_images:
        use = "Translate texts"
    return {
        "mode": mode,
        "icon": shown,
        "kind": kind,
        "use": use,
        "api_path": _API_PATHS.get(shown, ""),
        "tile_class": _tile_class(shown),
    }


def _traits(model: dict[str, Any] | None) -> dict[str, bool]:
    """What changes the kind of a model, whatever its engine."""
    return {"reads_images": (model or {}).get("reads_images", True), "translates": (model or {}).get("translates", False)}


def _support(model: dict[str, Any] | None) -> str:
    return SUPPORT_LABELS.get((model or {}).get("support", ""), "")


def _tile_class(mode: str) -> str:
    return f"tile--{mode.lower()}"


def model_modes(model: dict[str, Any]) -> list[str]:
    """Kinds of server this model can run as, the most likely first."""
    first = main_mode(model)
    modes = [mode for mode, key in LAUNCH_MODE_CAPABILITY_KEYS.items() if model.get(key)]
    return sorted(modes, key=lambda mode: mode != first)


def _failure(instance: InferenceInstance) -> Failure | None:
    """Why the model did not start, from its log."""
    try:
        return explain(resolve_log_file_path(instance.model_name, instance.port))
    except ValueError:
        return None


def _memory(instance: InferenceInstance) -> dict[str, Any] | None:
    """The choice between speed and memory, for a model that can leave something on the disk."""
    tables = model_tables(instance.model_name, instance.launch_mode)
    full, small = (
        estimate_instance_footprint_bytes(
            instance.model_name, with_memory_choice(instance.server_config, choice), launch_mode=instance.launch_mode)
        for choice in (PERFORMANCE, ECONOMY)
    )
    is_large = full > (gpu_limit_bytes() or 0) * _LARGE
    chosen = memory_choice(instance.server_config)
    if not (tables.can_move or tables.experts and (is_large or chosen != AUTOMATIC)):
        return None
    economy = instance.economy if instance.status in ("RUNNING", "LOADING") else {}
    left = "Its largest tables stay on the disk: the same answers, more slowly." if tables.can_move else ""
    if tables.experts:
        left += " What still does not fit is read from the disk too: several times slower."
    return {
        "chosen": chosen,
        "choices": (
            (AUTOMATIC, "Automatic", "Performance when there is room at the start. If not, Economy."),
            (PERFORMANCE, "Performance", f"Needs about {_gigabytes(full)}. Everything is in memory: the fastest."),
            (ECONOMY, "Economy", f"Needs {'at least' if tables.experts else 'about'} {_gigabytes(small)}. {left.strip()}"),
        ),
        "missing": f"{economy['missing'] / _GB:.1f} GB" if economy.get("missing") else "",
        "experts": _gigabytes(economy["experts"]) if economy.get("experts") else "",
    }


def _gigabytes(size: int) -> str:
    return f"{size / _GB:.0f} GB"


def _server_row(
    instance: InferenceInstance, model: dict[str, Any] | None, checks: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    enrich_instance_lifecycle_ui(instance)
    state, dot = STATES.get(instance.status_badge_variant, STATES["stopped"])
    if instance.transition_in_progress and instance.status != "LOADING":
        state = "Working…"
    return {
        "key": f"server-{instance.pk}",
        "replacement": instance.replacements.first(),
        "name": instance.model_name,
        "model": model,
        "instance": instance,
        "alias": (instance.server_config or {}).get("model_id") or instance.model_name,
        "state": state,
        "dot": dot,
        "dot_class": f"dot--{dot}",
        "is_on": instance.status in ("RUNNING", "LOADING"),
        # A model that sleeps is on: it wakes up at the next request.
        "is_enabled": instance.status in ("RUNNING", "LOADING") or dot == "asleep",
        "is_available": dot in ("ready", "busy", "asleep"),
        "can_try": can_try(instance),
        "mtp_advice": advice_for(instance),
        "memory": _memory(instance),
        "failure": _failure(instance) if dot == "failed" else None,
        "check": check_summary(instance, checks),
        "can_test": instance.status == "RUNNING" and instance.launch_mode in ("TEXT", "MULTIMODAL"),
        "support": _support(model),
        **model_kind(instance.launch_mode, **_traits(model)),
    }


def _model_row(model: dict[str, Any]) -> dict[str, Any]:
    modes = model_modes(model)
    return {
        "key": f"model-{model['name']}",
        "name": model["name"],
        "model": model,
        "instance": None,
        "alias": model["name"],
        "state": "Stopped",
        "dot": "stopped",
        "dot_class": "dot--stopped",
        "is_on": False,
        "is_enabled": False,
        "is_available": False,
        "support": _support(model),
        **model_kind(modes[0] if modes else "TEXT", **_traits(model)),
    }


def list_state() -> str:
    """Changes when the Models page has something new to show, whoever changed it."""
    from orchestrator.macs.place import downloads_elsewhere  # It needs this file.

    servers = [
        (pk, status, is_slot_lock_held_elsewhere(port), config, shared)
        for pk, status, port, config, shared in InferenceInstance.objects.order_by("pk").values_list(
            "pk", "status", "port", "server_config", "shared"
        )
    ]
    elsewhere = list(InferenceInstance.anywhere.filter(mac__isnull=False).order_by("pk").values_list(
        "pk", "status", "server_config", "same_as", "problem", "mac__is_here", "mac__is_aside", "mac__may_manage",
        "elsewhere__copy_of", "elsewhere__followed", "elsewhere__refused",
        "elsewhere__facts__check",
    ))
    downloads = [
        *ModelDownload.objects.filter(status="DOWNLOADING").order_by("pk").values_list("pk", flat=True),
        *(download["key"] for download in downloads_elsewhere()),
    ]
    return hashlib.sha256(json.dumps(
        [servers, elsewhere, downloads, checks_stamp(), held_for_others()], sort_keys=True).encode()).hexdigest()[:16]


def download_progress() -> dict[str, dict[str, str]]:
    """What is already on the disk of each download in progress; empty without any."""
    from orchestrator.macs.place import downloads_elsewhere  # It needs this file.

    downloads = ModelDownload.objects.filter(status="DOWNLOADING")
    done = {str(download.pk): written_so_far(download) for download in downloads}
    done |= {download["key"]: download["done"] for download in downloads_elsewhere()}
    return {"downloads": done} if done else {}


def written_so_far(download: ModelDownload) -> str:
    return f"{format_disk_size(_written_bytes(download.local_path))} so far"


def _written_bytes(folder: str) -> int:
    """Space really used: a file may have its final size before its content."""
    total = 0
    for path in Path(folder).rglob("*"):
        with suppress(OSError):  # A temporary file, renamed since.
            total += path.lstat().st_blocks * 512
    return total


def build_rows(
    models: list[dict[str, Any]],
    instances: Iterable[InferenceInstance],
    *,
    query: str = "",
    capability: str = "",
    sort: str = "name_asc",
) -> dict[str, list[dict[str, Any]]]:
    """Rows of the three lists: available to applications, off, and models that cannot run."""
    instances = list(instances)
    by_model: dict[str, list[InferenceInstance]] = {}
    for instance in instances:
        by_model.setdefault(instance.model_name, []).append(instance)

    # A server whose model was deleted or moved stays in the list, so that it can be removed.
    known = {model["name"] for model in models}
    orphans = [
        {
            "name": name,
            "disk_size_bytes": 0,
            "is_missing": True,
            "has_launch_mode": True,
            **{LAUNCH_MODE_CAPABILITY_KEYS[server.launch_mode]: True for server in servers},
        }
        for name, servers in by_model.items()
        if name not in known
    ]
    # The search also finds a model by its names in the apps, specialized ones included (MLX-267).
    searched = [
        {**model, "names": [name for server in by_model.get(model["name"], []) for name in instance_gateway_aliases(server)]}
        for model in [*models, *orphans]
    ]
    checks = read_checks()
    lists: dict[str, list[dict[str, Any]]] = {"available": [], "off": [], "unsupported": []}
    for model in apply_installed_models_filters(searched, query=query, capability=capability, sort=sort):
        servers = by_model.get(model["name"], [])
        if not servers:
            lists["off" if model["has_launch_mode"] else "unsupported"].append(_model_row(model))
        for server in servers:
            row = _server_row(server, None if model.get("is_missing") else model, checks)
            lists["available" if row["is_available"] else "off"].append(row)
    _add_memory_warnings([*lists["available"], *lists["off"]], instances)
    return lists


def _add_memory_warnings(rows: list[dict[str, Any]], instances: list[InferenceInstance]) -> None:
    """What the page says before it starts a model that is too large with those already running."""
    limit = gpu_limit_bytes()
    if limit is None:
        return
    used, free = running_bytes(instances), host_available_bytes() or limit
    for row in rows:
        if row["model"] and not row["is_on"]:
            config, part = (row["instance"].server_config, part_here(row["instance"])) if row["instance"] else (None, 1)
            row["memory_warning"] = start_warning(row["name"], config, row["mode"], limit=limit, used=used, part=part) or (
                "" if part < 1 else _slower_start(row["name"], config, row["mode"], free=min(free, limit - used)))


def _slower_start(name: str, config: dict[str, Any] | None, mode: str, *, free: int) -> str:
    """Before the start of a model that must read a part of its experts from the disk (MLX-299)."""
    tables = model_tables(name, mode)
    if not tables.experts or memory_choice(config) == PERFORMANCE:
        return ""
    full = estimate_instance_footprint_bytes(name, with_memory_choice(config, PERFORMANCE), launch_mode=mode)
    if full - tables.can_move <= free:
        return ""
    return (
        f"It needs about {_gigabytes(full - tables.can_move)}, and {_gigabytes(free)} is free now. "
        "It can start, but a part of it will be read from the disk for each word: it will write several times more slowly."
    )


def memory_summary(models: list[dict[str, Any]], instances: Iterable[InferenceInstance]) -> dict[str, Any]:
    """Memory of the Mac: what the files of running models take, and what is free now."""
    sizes = {model["name"]: model["disk_size_bytes"] for model in models}
    traits = {model["name"]: _traits(model) for model in models}
    total = load_mac_hardware_profile().total_ram_bytes
    available = host_available_bytes()
    held = [
        (
            f"{instance.model_name}, part of this Mac" if instance.shared else instance.model_name,
            model_kind(instance.launch_mode, **traits[instance.model_name])["tile_class"],
            sizes[instance.model_name] * part_here(instance),
        )
        for instance in instances
        if instance.status == "RUNNING" and sizes.get(instance.model_name)
    ]
    main = MacLink.objects.filter(role=MacLink.MAIN).first()
    held += [
        (f"Part of {part['model']}, for {main.name if main else 'another Mac'}", "tile--multimodal", part["size"])
        for part in held_for_others()
    ]
    parts = [
        {"name": name, "tile_class": tile, "gb": round(size / _GB, 1), "percent": round(100 * size / total, 1) if total else 0}
        for name, tile, size in held
    ]
    return {
        "parts": sorted(parts, key=lambda part: part["gb"], reverse=True),
        "used_gb": round(sum(part["gb"] for part in parts), 1),
        "total_gb": round(total / _GB) if total else None,
        "free_gb": round(available / _GB) if available else None,
    }
