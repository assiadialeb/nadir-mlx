"""Resolve gateway aliases to running MLX inference instances."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

from orchestrator import costs
from orchestrator.answer_defaults import CHAT_MODES
from orchestrator.gateway.caller import check_may_use, current_caller, unknown_model
from orchestrator.gateway.identity import Identity, identity_of
from orchestrator.gateway.router import (
    LAUNCH_MODE_API_PATH,
    GatewayRouteError,
    GatewayTarget,
)
from orchestrator.gateway.route_cache import RouteCacheSnapshot, get_route_snapshot
from orchestrator.gateway_aliases import (
    instance_gateway_alias,
    instance_gateway_aliases,
    normalize_gateway_aliases_list,
)
from orchestrator.reasoning_levels import reasoning_levels
from orchestrator.lifecycle_selectors import (
    get_idle_minutes,
    get_lifecycle_mode,
    is_pinned_lifecycle,
    speculative_wake_enabled,
    warmup_on_load_enabled,
)
from orchestrator.macs.links import base_url
from orchestrator.model_check import capabilities, read_checks
from orchestrator.model_utils import instance_reads_images
from orchestrator.models import InferenceInstance
from orchestrator.specialized_models import find_specialized
from orchestrator.security_utils import validate_server_bind_host
from orchestrator.translation import translation_of

_UNAVAILABLE_STATUSES = frozenset({"STOPPED", "FAILED", "LOADING"})


# The host of the models that several Macs can have. It is not a real address: ``Fleet`` answers for it.
MACS = "macs"


def _connect_host(instance: InferenceInstance) -> str:
    raw_host = str((instance.server_config or {}).get("host") or "127.0.0.1")
    if raw_host == "0.0.0.0":
        return "127.0.0.1"
    return validate_server_bind_host(raw_host)


def _downstream_model(instance: InferenceInstance, alias: str) -> str:
    """Return the model field value expected by the upstream MLX backend."""
    if instance.launch_mode == "TEXT":
        return "default_model"
    config = instance.server_config or {}
    return str(config.get("model_id") or instance.model_name or alias)


def _instance_max_concurrent_upstream(instance: InferenceInstance) -> int | None:
    """Per-instance override; None inherits gateway default, 0 disables the cap."""
    config = instance.server_config or {}
    raw = config.get("max_concurrent_upstream")
    if raw is None or raw == "":
        return None
    return int(raw)


def _instance_decode_concurrency(instance: InferenceInstance) -> int | None:
    """mlx-lm ``--decode-concurrency`` for TEXT rows (None = mlx default, no extra cap)."""
    if instance.launch_mode != "TEXT":
        return None
    advanced = (instance.server_config or {}).get("advanced") or {}
    raw = advanced.get("decode_concurrency")
    if raw is None or raw == "":
        return None
    return int(raw)


def _refuses_json(instance: InferenceInstance) -> bool:
    """With a draft model, mlx-lm cannot impose a JSON format. mlx-vlm answers it without its accelerator (MLX-257)."""
    advanced = (instance.server_config or {}).get("advanced") or {}
    return instance.launch_mode == "TEXT" and bool(advanced.get("draft_model"))


def _identity(instance: InferenceInstance, name: str) -> Identity | None:
    if instance.launch_mode not in CHAT_MODES:
        return None
    others = tuple(normalize_gateway_aliases_list((instance.server_config or {}).get("gateway_aliases"), primary_alias=name))
    if instance.mac_id:
        return Identity(name, others, tuple(instance.facts["real_names"]), instance.facts["has_system_role"])
    return identity_of(instance.model_name, name, others)


def target_for_name(target: GatewayTarget, instance: InferenceInstance, name: str) -> GatewayTarget:
    """The same model under another of its names."""
    special = find_specialized(instance.server_config, name)
    if special and target.translation:
        special = special.only_translates()
    identity = target.identity.specialized(special.name) if special and target.identity else target.identity
    return replace(target, alias=name, special=special, identity=identity)


def _gateway_target_from_instance(instance: InferenceInstance) -> GatewayTarget:
    resolved_alias = instance_gateway_alias(instance)
    translation = translation_of(instance)
    api_path = LAUNCH_MODE_API_PATH.get(instance.launch_mode)
    if not api_path:
        raise GatewayRouteError(
            status_code=500,
            code="unsupported_launch_mode",
            message=f"Launch mode '{instance.launch_mode}' is not supported by the gateway.",
        )
    return GatewayTarget(
        alias=resolved_alias,
        instance_id=instance.id,
        launch_mode=instance.launch_mode,
        host=_connect_host(instance),
        port=instance.port,
        upstream_model=_downstream_model(instance, resolved_alias),
        api_path=api_path,
        max_concurrent_upstream=_instance_max_concurrent_upstream(instance),
        decode_concurrency=_instance_decode_concurrency(instance),
        reasoning_levels=_levels(instance),
        reasoning_level=str((instance.server_config or {}).get("reasoning_effort") or ""),
        thinking_limit=((instance.server_config or {}).get("advanced") or {}).get("thinking_budget"),
        refuses_json=_refuses_json(instance),
        reads_images=_reads_images(instance),
        protection=tuple((instance.server_config or {}).get("protection") or ()),
        summarize=bool((instance.server_config or {}).get("summarize")),
        # A translation presents nobody, and an instruction would be refused.
        identity=None if translation else _identity(instance, resolved_alias),
        translation=translation,
    )


def on_macs(target: GatewayTarget, number: int, rows: list[InferenceInstance]) -> GatewayTarget:
    """A model that helpers have: the Mac is chosen when the request leaves (MLX-227). ``number``: the row of the name."""
    return replace(
        target, helper=f"https://{MACS}/{number}",
        refuses_json=any(map(_refuses_json, rows)), reads_images=all(map(_reads_images, rows)),
    )


def engines_of(number: int, without: int | None = None) -> list[GatewayTarget]:
    """The engines that can answer now for a model. Without a ready one, a helper that will wake it.

    ``without``: the engine that has just stopped.
    """
    row = InferenceInstance.answering().filter(pk=number).first()
    if row is None:
        return []
    target, rows = _gateway_target_from_instance(row), [helper for helper in row.engines_of_helpers() if helper.pk != without]
    here = [target] if not row.mac_id and row.pk != without and row.status == "RUNNING" else []
    ready = [helper for helper in rows if helper.status == "RUNNING"]
    return here + [_on_helper(target, helper) for helper in ready or (rows[:1] if not here else [])]


def _on_helper(target: GatewayTarget, row: InferenceInstance) -> GatewayTarget:
    return replace(
        target, instance_id=row.pk, helper=f"{base_url(row.mac.address, row.mac.port)}/engines/{row.elsewhere['id']}",
        max_concurrent_upstream=row.facts["places"] or 0, decode_concurrency=None,
    )


def _levels(instance: InferenceInstance) -> tuple[str, ...]:
    if instance.mac_id:
        return tuple(instance.facts["reasoning_levels"])
    return reasoning_levels(instance.model_name) if instance.launch_mode == "MULTIMODAL" else ()


def _reads_images(instance: InferenceInstance) -> bool:
    return instance.launch_mode != "MULTIMODAL" or instance_reads_images(instance)


def _nadir_model_metadata(
    instance: InferenceInstance, checks: dict[str, dict[str, Any]], status: str,
) -> dict[str, object]:
    config = instance.server_config or {}
    can_do = capabilities(instance, checks)
    return {
        "launch_mode": instance.launch_mode,
        "tool_parser_type": str(config.get("tool_parser_type") or ""),
        "nadir": {
            "reads_images": instance_reads_images(instance),
            **({"translates": True} if translation_of(instance) else {}),
            "lifecycle_mode": get_lifecycle_mode(instance.server_config),
            "status": status.lower(),
            "idle_minutes": get_idle_minutes(instance.server_config),
            "pinned": is_pinned_lifecycle(instance.server_config),
            "warmup_on_load": warmup_on_load_enabled(instance.server_config),
            "speculative_wake": speculative_wake_enabled(instance.server_config),
            **({"capabilities": can_do} if can_do else {}),
        },
    }


def _record_alias_status(
    alias_status: dict[str, str],
    instance: InferenceInstance,
) -> None:
    for alias in instance_gateway_aliases(instance):
        alias_key = alias.casefold()
        if alias_key not in alias_status:
            alias_status[alias_key] = instance.status


def _register_running_aliases(
    running_targets: dict[str, GatewayTarget],
    instance: InferenceInstance,
) -> None:
    engines = instance.engines_of_helpers() if instance.mac_id else []
    if not engines and (instance.status != "RUNNING" or instance.mac_id):
        return
    try:
        base_target = _gateway_target_from_instance(instance)
        base_target = on_macs(base_target, instance.pk, engines) if engines else base_target
    except GatewayRouteError:
        return
    for alias in instance_gateway_aliases(instance):
        alias_key = alias.casefold()
        if alias_key in running_targets:
            continue
        running_targets[alias_key] = target_for_name(base_target, instance, alias)


def _append_model_entry(
    model_entries: list[dict[str, object]],
    seen_model_aliases: set[str],
    instance: InferenceInstance,
    created_at: int,
    checks: dict[str, dict[str, Any]],
    status: str,
    prices: dict[str, dict[str, str]],
) -> None:
    has_tokens = instance.launch_mode in CHAT_MODES
    metadata = _nadir_model_metadata(instance, checks, status)
    for alias in instance_gateway_aliases(instance):
        alias_key = alias.casefold()
        if alias_key in seen_model_aliases:
            continue
        seen_model_aliases.add(alias_key)
        model_entries.append(
            {
                "id": alias,
                "object": "model",
                "created": created_at,
                "owned_by": "nadir",
                "metadata": metadata,
                **({"pricing": prices[alias_key]} if has_tokens and alias_key in prices else {}),
            }
        )


def _ready_on_helpers() -> set[int]:
    """The models that a helper has in memory."""
    rows = InferenceInstance.anywhere.filter(mac__is_here=True, mac__is_aside=False, problem="", status="RUNNING")
    return {same_as or pk for pk, same_as in rows.values_list("pk", "same_as")}


def build_route_snapshot_from_db() -> RouteCacheSnapshot:
    """Load all gateway routing data from the database in one pass."""
    running_targets: dict[str, GatewayTarget] = {}
    alias_status: dict[str, str] = {}
    model_entries: list[dict[str, object]] = []
    seen_model_aliases: set[str] = set()
    created_at = int(time.time())

    instances = list(InferenceInstance.answering())
    for instance in sorted(instances, key=lambda row: row.created_at, reverse=True):
        _record_alias_status(alias_status, instance)
        _register_running_aliases(running_targets, instance)

    checks, on_helpers, prices = read_checks(), _ready_on_helpers(), costs.prices_for_apps()
    for instance in sorted(instances, key=lambda row: row.model_name):
        status = "RUNNING" if instance.pk in on_helpers else "STOPPED" if instance.mac_id else instance.status
        _append_model_entry(model_entries, seen_model_aliases, instance, created_at, checks, status, prices)

    return RouteCacheSnapshot(
        built_at=time.monotonic(),
        running_targets=running_targets,
        alias_status=alias_status,
        models_payload={"object": "list", "data": model_entries},
    )


def _route_error_for_alias(snapshot: RouteCacheSnapshot, alias: str) -> GatewayRouteError:
    alias_key = alias.casefold()
    status = snapshot.alias_status.get(alias_key)
    if status is None:
        return unknown_model(alias)
    if status in _UNAVAILABLE_STATUSES:
        return GatewayRouteError(
            status_code=503,
            code="model_unavailable",
            message=(
                f"Instance '{alias}' is {status.lower()} and cannot serve requests."
            ),
        )
    return GatewayRouteError(
        status_code=503,
        code="model_unavailable",
        message=f"Instance '{alias}' is not ready.",
    )


def resolve_gateway_target(alias: str) -> GatewayTarget:
    """Map a client-facing gateway alias to a running inference instance."""
    cleaned = (alias or "").strip()
    if not cleaned:
        raise GatewayRouteError(
            status_code=400,
            code="invalid_model",
            message="The model field is required.",
        )

    snapshot = get_route_snapshot()
    target = snapshot.running_targets.get(cleaned.casefold())
    if target is not None:
        return target
    raise _route_error_for_alias(snapshot, cleaned)


def list_running_gateway_models() -> dict[str, object]:
    """Build an OpenAI-compatible model list from the gateway aliases that the caller can use."""
    payload, caller = get_route_snapshot().models_payload, current_caller()
    if caller.is_administrator:
        return payload
    return {**payload, "data": [entry for entry in payload["data"] if caller.may_use(entry["id"])]}


def get_gateway_model(model_id: str) -> dict[str, object]:
    """Return one OpenAI-compatible model object by gateway alias."""
    cleaned = (model_id or "").strip()
    if not cleaned:
        raise GatewayRouteError(
            status_code=400,
            code="invalid_model",
            message="The model id is required.",
        )
    check_may_use(cleaned)
    snapshot = get_route_snapshot()
    wanted = cleaned.casefold()
    for entry in snapshot.models_payload.get("data", []):
        if not isinstance(entry, dict):
            continue
        entry_id = entry.get("id")
        if isinstance(entry_id, str) and entry_id.casefold() == wanted:
            from orchestrator.lifecycle_services import maybe_speculative_wake

            maybe_speculative_wake(cleaned)
            return entry
    raise unknown_model(cleaned)
