"""The models of the other Macs, in the Models page of the main one (MLX-242)."""

from __future__ import annotations

from typing import Any

from orchestrator.gateway_aliases import instance_gateway_aliases
from orchestrator.lifecycle_selectors import is_on_demand_lifecycle
from orchestrator.macs.orders import KEPT
from orchestrator.model_rows import STATES, model_kind
from orchestrator.models import InferenceInstance


def rows_of_helpers(*, query: str = "", capability: str = "") -> dict[str, list[dict[str, Any]]]:
    """In the lists of the page: available to applications, and off."""
    lists: dict[str, list[dict[str, Any]]] = {"available": [], "off": []}
    models = InferenceInstance.anywhere.filter(mac__isnull=False, stand_in_for__isnull=True)
    for model in models.select_related("mac").prefetch_related("twins").order_by("model_name", "pk"):
        row = _row(model)
        if capability in ("", row["icon"]) and query.lower() in f"{row['name']} {' '.join(row['names'])} {row['mac'].name}".lower():
            lists["available" if row["is_available"] else "off"].append(row)
    return lists


def page_data(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """What the options sheet needs for these models, by number."""
    models = [row["instance"] for row in rows if row.get("mac")]
    return {
        "configs": {str(model.pk): model.server_config or {} for model in models},
        "elsewhere": {
            str(model.pk): {
                "fields": model.facts.get("fields"), "kept": list(KEPT), "alwaysThinks": bool(model.facts["reasoning_levels"]),
            } for model in models
        },
    }


def _row(model: InferenceInstance) -> dict[str, Any]:
    state, dot = _state(model)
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
        "dot_class": f"dot--{dot}",
        "is_enabled": dot in ("ready", "busy", "asleep"),
        "is_available": dot in ("ready", "busy", "asleep") and not (model.problem or model.mac.is_aside),
        # What turning it off does, for the window that asks.
        "when": "asleep" if dot == "asleep" else "on_demand" if is_on_demand_lifecycle(model.server_config) else "other",
        "is_on": dot in ("ready", "busy"),
        "can_manage": model.mac.is_here and model.mac.may_manage,
        **model_kind(model.launch_mode, reads_images=model.facts["reads_images"]),
    }


def _state(model: InferenceInstance) -> tuple[str, str]:
    if not model.mac.is_here:
        return "Not available", "failed"
    if model.status == "STOPPED":
        return STATES["sleeping" if is_on_demand_lifecycle(model.server_config) else "stopped"]
    return STATES[model.status.lower()]
