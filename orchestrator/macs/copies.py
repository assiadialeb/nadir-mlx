"""One model on several Macs has the same settings everywhere (MLX-249).

The first row that has the model leads, on the main Mac when it has it. The others are its copies. When the settings of
the leader change, each copy receives them once, even if its Mac comes back later. A copy changed on its own Mac is not
changed again without the user.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, NamedTuple

from django.db import transaction

from orchestrator.models import InferenceInstance

# What depends on the memory and the files of a Mac.
OWN = frozenset({
    "max_concurrent_upstream", "prompt_cache", "prompt_cache_size", "prompt_cache_bytes", "adapter_path", "voices_path", "loras",
    "draft_model", "draft_kind", "draft_block_size", "num_draft_tokens",
    "decode_concurrency", "prompt_concurrency", "prefill_step_size",
})
# What the main Mac decides alone, or what only the page of a helper changes.
_NOT_SENT = frozenset({"protection", "specialized", "summarize", "host", "trust_remote_code", "registry"})


class Told(NamedTuple):
    """What a helper answered to the settings of a copy."""

    copy: int
    version: str
    config: dict[str, Any]
    refused: str


def own_settings(config: dict[str, Any]) -> dict[str, Any]:
    return _part(config, is_own=True)


def shared_settings(config: dict[str, Any]) -> dict[str, Any]:
    return _part(config, is_own=False)


def _part(config: dict[str, Any], *, is_own: bool) -> dict[str, Any]:
    def part(options: dict[str, Any]) -> dict[str, Any]:
        return {name: value for name, value in options.items()
                if (name in OWN) is is_own and name not in _NOT_SENT and value not in (None, "", {}, [])}

    advanced = part(config.get("advanced") or {})
    return {**part({**config, "advanced": None}), **({"advanced": advanced} if advanced else {})}


def with_settings_of(leader: InferenceInstance, own: dict[str, Any]) -> dict[str, Any]:
    """The settings of a copy: those of its leader, and what depends on its Mac."""
    mine, shared = own_settings(own), shared_settings(leader.server_config or {})
    return {**mine, **shared, "advanced": {**mine.get("advanced", {}), **shared.get("advanced", {})}}


def version(leader: InferenceInstance) -> str:
    """Changes with the settings that the copies share."""
    shared = [leader.launch_mode, shared_settings(leader.server_config or {})]
    return hashlib.sha256(json.dumps(shared, sort_keys=True).encode()).hexdigest()[:16]


def leader_of(copy: InferenceInstance) -> InferenceInstance | None:
    return InferenceInstance.anywhere.filter(pk=copy.elsewhere.get("copy_of")).first()


def is_late(copy: InferenceInstance, leader: InferenceInstance) -> bool:
    return copy.elsewhere.get("followed") != version(leader)


def waiting() -> dict[int, tuple[InferenceInstance, InferenceInstance]]:
    """For each Mac that can receive settings now: one copy, and its leader."""
    rows = {row.pk: row for row in InferenceInstance.anywhere.select_related("mac")}
    found = {}
    for copy in rows.values():
        leader = rows.get(copy.elsewhere.get("copy_of"))
        if leader and copy.mac.is_here and copy.mac.may_manage and is_late(copy, leader):
            found.setdefault(copy.mac_id, (copy, leader))
    return found


@transaction.atomic
def note(told: Told) -> None:
    """The same settings are not sent twice, accepted or not."""
    copy = InferenceInstance.anywhere.filter(pk=told.copy).first()
    if copy is None:
        return
    copy.elsewhere |= {"followed": told.version, "refused": told.refused}
    if not told.refused:
        kept = {name: value for name, value in (copy.server_config or {}).items() if name in _NOT_SENT}
        copy.server_config = {**told.config, **kept}
    copy.save(update_fields=["elsewhere", "server_config"])


@transaction.atomic
def ask_again(copy: InferenceInstance) -> None:
    """The user wants the settings of the leader there."""
    copy.refresh_from_db()
    copy.elsewhere |= {"followed": "", "refused": ""}
    copy.save(update_fields=["elsewhere"])
