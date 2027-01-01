"""The Macs in the Models page of the main one: one line for a model, wherever it runs (MLX-242, MLX-249)."""

from __future__ import annotations

import json
from typing import Any

from orchestrator.gateway_aliases import instance_gateway_aliases
from orchestrator.gpu_memory import held_for_others
from orchestrator.lifecycle_selectors import enrich_instance_lifecycle_ui, is_on_demand_lifecycle
from orchestrator.macs import copies
from orchestrator.macs.engines import RULES, has_same_files, what_differs
from orchestrator.macs.files import partial_models
from orchestrator.macs.offer import tell_shared
from orchestrator.macs.orders import KEPT
from orchestrator.model_check import check_summary
from orchestrator.model_rows import STATES, model_kind
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.playground import can_try
from orchestrator.server_config_schema import ALL_FIELD_SPECS, OPS_FIELDS
from orchestrator.ui_selectors import has_words

Row = dict[str, Any]


def add_macs(lists: dict[str, list[Row]], to_install_on: list[MacLink], *, query: str = "", capability: str = "") -> None:
    """Add the models of the helpers to the lists of the page: available to applications, and off."""
    leaders, others = _models_of_helpers()
    rows = [_with_places(row, others) for row in [*lists["available"], *lists["off"]]]
    for model in leaders:
        row = _row(model)
        if capability not in ("", row["icon"]) or not has_words(_searched(row), query):
            continue
        here = []
        files = next((mine for mine in rows if not mine["instance"] and has_same_files(mine["name"], model)), None)
        if files:  # This Mac has them too, and never used them.
            rows.remove(files)
            here = [_here(files, model)]
        rows.append({**row, "places": [*here, _place(model), *_copies(row, others)]})
    lists["available"], lists["off"] = [], []
    for row in rows:
        row["line"] = _line(row)
        known = [place["mac"] for place in row["places"]]
        row["to_add"] = [link for link in to_install_on if link not in known and not row.get("pieces")]
        lists["available" if row["line"]["is_available"] else "off"].append(row)


def _with_places(row: Row, others: dict[int, list[InferenceInstance]]) -> Row:
    """A shared model has one place: this Mac starts and stops the parts of the others."""
    if row["instance"] and row["instance"].shared:
        tell_shared(row)
        return {**row, "places": [_here(row)]}
    return {**row, "places": [_here(row), *_copies(row, others)]}


def take_held(lists: dict[str, list[Row]], main: MacLink | None) -> list[Row]:
    """On a helper: the models that it runs a part of, out of the other lists. The main Mac starts and stops them."""
    parts = {part["model"]: part for part in held_for_others()}
    held = []
    for name in ("available", "off"):
        for row in [row for row in lists[name] if row["name"] in parts]:
            lists[name].remove(row)
            part = parts.pop(row["name"])
            line = {**row["line"], "state": "Runs its part", "dot_class": "dot--ready"}
            held.append({**row, "line": line, "held": {**part, "gb": round(part["size"] / 1024**3), "main": main}})
    return held


def partial_rows() -> list[Row]:
    """On a helper: the models that it only has a part of. None of them is a model of this Mac (MLX-296)."""
    working = {part["model"] for part in held_for_others()}
    return [{**model, "is_on": model["name"] in working} for model in partial_models()]


def _models_of_helpers() -> tuple[list[InferenceInstance], dict[int, list[InferenceInstance]]]:
    """Those that have their own line, and the copies of each model."""
    every = InferenceInstance.anywhere.filter(stand_in_for__isnull=True)
    models = every.filter(mac__isnull=False).select_related("mac").prefetch_related("twins").order_by("model_name", "pk")
    known = set(every.values_list("pk", flat=True))
    leaders: list[InferenceInstance] = []
    others: dict[int, list[InferenceInstance]] = {}
    for model in models:
        leader = model.elsewhere.get("copy_of")
        (others.setdefault(leader, []) if leader in known else leaders).append(model)
    return leaders, others


def _searched(row: Row) -> str:
    return " ".join([row["name"], *row["names"], row["mac"].name])


def managed_rows(leader: InferenceInstance) -> list[InferenceInstance]:
    """The model on each Mac that this one can turn on or off."""
    rows = [leader, *InferenceInstance.anywhere.filter(elsewhere__copy_of=leader.pk).select_related("mac")]
    return [row for row in rows if not row.mac_id or _can_manage(row)]


def page_data(rows: list[Row]) -> Row:
    """What the options sheet needs for the models of the helpers, by number."""
    led = [row["instance"] for row in rows if row.get("mac")]
    copied = [place["instance"] for row in rows for place in row["places"] if place["is_copy"]]
    shared = [field.name for field in (*ALL_FIELD_SPECS, *OPS_FIELDS) if field.name not in copies.OWN]
    return {
        "configs": {
            **{str(model.pk): model.server_config or {} for model in led},
            **{str(model.pk): copies.own_settings(model.server_config or {}) for model in copied},
        },
        "elsewhere": {
            **{str(model.pk): _options(model, list(KEPT)) for model in led},
            **{str(model.pk): {**_options(model, shared), "isCopy": True} for model in copied},
        },
    }


def _options(model: InferenceInstance, kept: list[str]) -> Row:
    return {"fields": model.facts.get("fields"), "kept": kept, "alwaysThinks": bool(model.facts["reasoning_levels"])}


def _row(model: InferenceInstance) -> Row:
    state, dot = _state(model)
    enrich_instance_lifecycle_ui(model)
    names = instance_gateway_aliases(model)
    return {
        "key": f"mac-{model.pk}",
        "mac": model.mac,
        "instance": model,
        "name": model.model_name,
        "names": names,
        "alias": names[0],
        "is_only": not (model.problem or model.same_as_id or model.twins.all()),
        "state": state,
        "dot": dot,
        "is_on": dot in ("ready", "busy"),
        "can_manage": _can_manage(model),
        "check": check_summary(model, {}),
        "can_try": can_try(model),
        **model_kind(
            model.launch_mode, reads_images=model.facts["reads_images"], translates=bool(model.facts.get("languages")),
        ),
    }


def _state(model: InferenceInstance) -> tuple[str, str]:
    if not model.mac.is_here:
        return "Not available", "failed"
    if model.status == "STOPPED":
        return STATES["sleeping" if is_on_demand_lifecycle(model.server_config) else "stopped"]
    return STATES[model.status.lower()]


def _can_manage(model: InferenceInstance) -> bool:
    return model.mac.is_here and model.mac.may_manage


# --- Where it runs ---


def _here(row: Row, leader: InferenceInstance | None = None) -> Row:
    """This Mac. ``leader``: it has the files only, and takes the settings of the other Mac."""
    model = row["instance"]
    config = leader.server_config or {} if leader else {}
    given = {**copies.shared_settings(config), **{name: config[name] for name in RULES if config.get(name)}}
    return {
        "name": "This Mac", "mac": None, "instance": model, "model": row["name"], "is_copy": False, "can_manage": True,
        "mode": leader.launch_mode if leader else row["mode"], "settings": json.dumps(given) if leader else "",
        "memory_warning": row.get("memory_warning"),
        **_use(row["state"], row["dot"], model.server_config if model else None, is_used=True),
    }


def _copies(row: Row, others: dict[int, list[InferenceInstance]]) -> list[Row]:
    leader = row["instance"]
    return [_place(model, leader) for model in others.get(leader.pk, [])] if leader else []


def _place(model: InferenceInstance, leader: InferenceInstance | None = None) -> Row:
    is_late = leader is not None and copies.is_late(model, leader)
    return {
        "name": model.mac.name, "mac": model.mac, "instance": model, "model": model.model_name, "is_copy": leader is not None,
        "can_manage": _can_manage(model), "mode": model.launch_mode,
        "differs": ", ".join(what_differs(model, leader)) if leader and model.problem else "",
        "is_late": is_late, "refused": model.elsewhere.get("refused", ""),
        **_use(*_state(model), model.server_config, is_used=not (model.problem or model.mac.is_aside)),
    }


def _use(state: str, dot: str, config: Row | None, *, is_used: bool) -> Row:
    is_enabled = dot in ("ready", "busy", "asleep")
    return {
        "state": state, "dot": dot, "dot_class": f"dot--{dot}", "is_enabled": is_enabled, "is_used": is_used,
        "is_available": is_enabled and is_used,
        # What turning it off does, for the window that asks.
        "when": "asleep" if dot == "asleep" else "on_demand" if is_on_demand_lifecycle(config) else "other",
    }


def _line(row: Row) -> Row:
    """One state for all the Macs."""
    places = row["places"]
    if len(places) == 1:
        return places[0]
    used = {place["dot"]: place for place in reversed(places) if place["is_used"]}
    shown = next((used[dot] for dot in ("ready", "busy", "asleep") if dot in used), places[0])
    running = sum(place["dot"] == "ready" and place["is_used"] for place in places)
    number = f"{len(places)} Macs" if running == len(places) else f"{running} of {len(places)}"
    return {**shown, "state": f"Running on {number}"} if running else shown
