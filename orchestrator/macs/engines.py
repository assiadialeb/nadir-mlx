"""What each Mac can run: a helper announces its models, the main Mac keeps them beside its own (MLX-226).

A model of a helper is a row of ``InferenceInstance`` with a ``mac``. The lists of this Mac do not show it, so nothing
here starts, stops or frees it. Its names and settings come from its Mac; its protection rules are chosen on this one.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO, Literal

from django.db import transaction
from pydantic import BaseModel, Field, field_validator

from orchestrator.answer_defaults import CHAT_MODES
from orchestrator.gateway.identity import identity_of
from orchestrator.gateway.selectors import _gateway_target_from_instance
from orchestrator.gateway.upstream_concurrency import global_max_concurrent_upstream, resolve_max_concurrent_upstream
from orchestrator.gateway_aliases import instance_gateway_aliases, validate_gateway_alias_format
from orchestrator.macs import copies
from orchestrator.macs.split import files_of_part
from orchestrator.model_check import capabilities, check_of, read_checks
from orchestrator.model_utils import instance_reads_images, resolve_model_dir
from orchestrator.models import GroupModel, InferenceInstance, MacLink
from orchestrator.playground_tools import uses_tools
from orchestrator.protection import keep_protection
from orchestrator.specialized_models import keep_tools, without_what_stays_here
from orchestrator.reasoning_levels import reasoning_levels
from orchestrator.server_config_schema import own_fields_for_ui
from orchestrator.skills import context_tokens
from orchestrator.specialized_models import specialized_models
from orchestrator.translation import instance_languages, menu_of
from orchestrator.voice_options import added_voices, has_described_voice, voices_of

_MOST = 200
# Settings that do not change an answer, or that the main Mac decides.
_FREE = (copies.OWN - {"adapter_path", "voices_path", "loras"}) | {
    "model_id", "gateway_aliases", "specialized", "protection", "summarize", "ops", "host", "registry",
    "reasoning_effort", "advanced",
}
# Two rows that differ by one of these are two models, whatever their settings.
_IDENTITY = {"files", "kind", "conversation template"}
# What the main Mac decides for the model, on every Mac.
RULES = ("protection", "specialized")
_READ_WHOLE = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "model_index.json")
_TEMPLATES = ("chat_template.jinja", "chat_template.json")
_INDEX = "model.safetensors.index.json"
_WEIGHTS = (".safetensors", ".npz")
_LONGEST_HEADER = 100 * 1024 * 1024


class Check(BaseModel):
    """What the model can really do, as its Mac tried it."""

    results: dict[str, bool | None] = {}
    at: datetime | None = None
    is_waiting: bool = False


class Facts(BaseModel):
    """What only the Mac that has the files can say."""

    reads_images: bool = False
    reasoning_levels: tuple[str, ...] = ()
    capabilities: dict[str, bool | None] | None = None
    real_names: tuple[str, ...] = ()
    has_system_role: bool = True
    # Requests at once. None: no limit.
    places: int | None = None
    # The options of an audio model that are not those of its kind (MLX-242).
    fields: list[dict[str, Any]] | None = None
    # For the details and the Playground of the main Mac (MLX-250).
    check: Check | None = None
    context: int | None = None
    uses_tools: bool = False
    voices: tuple[tuple[str, str], ...] | None = None
    is_described: bool = False
    # Of a model made to translate: those of the menus.
    languages: dict[str, str] = {}
    files: str = ""
    template: str = ""


class Engine(BaseModel):
    """A model of a helper, as it announces it."""

    id: int
    folder: str = Field(max_length=255)
    mode: Literal["TEXT", "MULTIMODAL", "EMBEDDING", "RERANKER", "IMAGE", "TTS", "STT"]
    status: Literal["LOADING", "RUNNING", "STOPPED", "FAILED"]
    config: dict[str, Any]
    facts: Facts

    @field_validator("config")
    @classmethod
    def _has_good_names(cls, config: dict[str, Any]) -> dict[str, Any]:
        specialized_models(config)
        for name in instance_gateway_aliases(InferenceInstance(model_name="model", server_config=config)):
            validate_gateway_alias_format(name)
        return config


class Engines(BaseModel):
    engines: list[Engine] = Field(default=[], max_length=_MOST)


# --- On a helper ---


def my_engines() -> list[dict[str, Any]]:
    checks = read_checks()
    return [
        Engine(
            id=row.pk, folder=row.model_name, mode=row.launch_mode, status=row.status,
            config={"model_id": row.model_name, **(row.server_config or {})}, facts=_facts(row, checks),
        ).model_dump(mode="json")
        for row in InferenceInstance.objects.order_by("pk")[:_MOST]
    ]


def _facts(row: InferenceInstance, checks: dict[str, dict[str, Any]]) -> Facts:
    who = identity_of(row.model_name, "", ())
    files, template = fingerprints(row)
    return Facts(
        reads_images=instance_reads_images(row), reasoning_levels=reasoning_levels(row.model_name),
        capabilities=capabilities(row, checks), real_names=who.real, has_system_role=who.has_system_role,
        files=files, template=template, places=_places(row),
        fields=own_fields_for_ui(
            [row.model_name], {row.model_name: added_voices(row.model_name, row.server_config)}
        ).get(row.launch_mode, {}).get(row.model_name),
        check=check_of(row, checks), **_for_the_playground(row),
    )


def _for_the_playground(row: InferenceInstance) -> dict[str, Any]:
    if row.launch_mode in CHAT_MODES:
        return {"context": context_tokens(row), "uses_tools": uses_tools(row), "languages": menu_of(instance_languages(row))}
    if row.launch_mode == "TTS":
        return {"voices": voices_of(row), "is_described": has_described_voice(row)}
    return {}


def _places(row: InferenceInstance) -> int | None:
    limits = [resolve_max_concurrent_upstream(_gateway_target_from_instance(row)), global_max_concurrent_upstream()]
    return min(filter(None, limits), default=None)


def fingerprints(row: InferenceInstance) -> tuple[str, str]:
    """The fingerprints of the files of a model of this Mac, and of its conversation template."""
    try:
        folder = resolve_model_dir(row.model_name)
        paths = [path for path in sorted(folder.rglob("*")) if not path.relative_to(folder).parts[0].startswith(".")]
        files = [_stat(folder, path) for path in paths if path.name in _READ_WHOLE or path.suffix in _WEIGHTS]
        templates = [_stat(folder, path) for path in paths if path.name in _TEMPLATES]
    except (OSError, ValueError):
        return "", ""
    if not any(name.endswith(_WEIGHTS) for name, *_ in files):
        return "", ""
    return _print_of(str(folder), tuple(files)), _print_of(str(folder), tuple(templates))


def part_fingerprint(folder_name: str, parts: list[int], rank: int, direct: bool = False) -> str:
    """The fingerprint of the files that a part needs. Empty: this Mac does not have them all."""
    try:
        folder = resolve_model_dir(folder_name)
        small = [name for name in (*_READ_WHOLE, *_TEMPLATES, _INDEX) if (folder / name).is_file()]
        files = tuple(_stat(folder, folder / name) for name in [*small, *sorted(files_of_part(folder, parts, rank, direct))])
        return _print_of(str(folder), files)
    except (OSError, ValueError):
        return ""


def _stat(folder: Path, path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return str(path.relative_to(folder)), stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=2 * _MOST)
def _print_of(folder: str, files: tuple[tuple[str, int, int], ...]) -> str:
    """Read again only when a file changes. The weights are known by their size and their start: they are too large."""
    whole = hashlib.sha256()
    for name, size, _changed in files:
        whole.update(f"\n{name} {size}\n".encode())
        with (Path(folder) / name).open("rb") as file:
            whole.update(file.read(_start_of_weights(file) if name.endswith(_WEIGHTS) else -1))
    return whole.hexdigest()


def _start_of_weights(file: BinaryIO) -> int:
    """The names and shapes of the weights are there, after their length."""
    return min(int.from_bytes(file.read(8), "little"), _LONGEST_HEADER)


# --- On the main Mac ---


@transaction.atomic
def keep_engines(link: MacLink, engines: Iterable[Engine]) -> bool:
    """Write what a helper announces. Says whether something changed."""
    known = {row.elsewhere["id"]: row for row in InferenceInstance.anywhere.filter(mac=link)}
    changed = False
    for engine in engines:
        row = known.pop(engine.id, None) or InferenceInstance(mac=link, port=0, problem="Not compared yet.")
        rules_of, elsewhere = _kept_here(row, engine.config) if row.pk else (engine.config, row.elsewhere)
        changed |= _update(row, {
            "model_name": engine.folder, "launch_mode": engine.mode, "status": engine.status,
            "server_config": _with_rules(engine.config, rules_of),
            "elsewhere": {**elsewhere, "id": engine.id, "facts": engine.facts.model_dump(mode="json")},
        })
    for gone in known.values():
        gone.delete()
    return changed or bool(known)


def _kept_here(row: InferenceInstance, announced: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The settings whose rules and tools this model keeps, and what this Mac knows of it."""
    config, elsewhere = row.server_config, row.elsewhere
    asked = elsewhere.get("renamed", [])
    if asked and _said(asked) == _said(announced.get("specialized") or []):
        # Its Mac has the change that the user asked from here: each name has the rules that go with it (MLX-259).
        return {**config, "specialized": asked}, {name: value for name, value in elsewhere.items() if name != "renamed"}
    # With those of the names that the user has just changed from this Mac (MLX-250).
    return {**config, "specialized": [*asked, *(config.get("specialized") or [])]}, elsewhere


def _said(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return list(map(without_what_stays_here, items))


def _with_rules(config: dict[str, Any], rules_of: dict[str, Any]) -> dict[str, Any]:
    """These settings, with the protection rules and the tools of others. The summaries need the files of the model: none."""
    rules = rules_of.get("protection") or []
    before = rules_of.get("specialized") or []
    # The names that this Mac has just changed come first there. For the tools, they are the last word.
    items = keep_tools(keep_protection(config.get("specialized") or [], before, rules), before[::-1])
    return {
        **config, "protection": rules, "summarize": False,
        "specialized": [{key: value for key, value in item.items() if key != "summarize"} for item in items],
    }


def _update(row: InferenceInstance, values: dict[str, Any]) -> bool:
    if row.pk and all(getattr(row, name) == value for name, value in values.items()):
        return False
    for name, value in values.items():
        setattr(row, name, value)
    row.save()
    return True


@transaction.atomic
def compare() -> bool:
    """One name, one model: a name stays with the Mac that had it first. Says whether something changed.

    A name that comes from a helper for the first time is closed to every group (ADR 010).
    """
    taken = {name.casefold(): row for row in InferenceInstance.objects.order_by("pk") for name in instance_gateway_aliases(row)}
    leaders = {row.pk: row for row in InferenceInstance.objects.all()}
    changed = False
    helpers = InferenceInstance.anywhere.filter(mac__isnull=False).select_related("mac").order_by("mac_id", "pk")
    for row in sorted(helpers, key=lambda row: not _leads(row)):
        names = [name.casefold() for name in instance_gateway_aliases(row)]
        others = list(dict.fromkeys(taken[name] for name in names if name in taken)) or _renamed(row, leaders)
        problem, same = _same_as(row, others)
        held = [] if problem else [name for name in names if not same or taken.get(name) == same]
        if not problem and not same:
            taken.update(dict.fromkeys(names, row))
            leaders[row.pk] = row
            GroupModel.objects.filter(name__in=set(held) - set(row.elsewhere.get("held", ()))).delete()
        changed |= _update(row, {
            "problem": problem, "same_as": same, "elsewhere": {**row.elsewhere, "held": held, **_copy(row, others)},
            # When the first Mac removes the model, its rules stay.
            "server_config": _with_rules(row.server_config, same.server_config or {}) if same else row.server_config,
        })
    return changed


def _same_as(row: InferenceInstance, others: list[InferenceInstance]) -> tuple[str, InferenceInstance | None]:
    """Why this model cannot be used, or the one that it is a copy of."""
    problem = next(filter(None, (_difference(row, other) for other in others)), "")
    same = others[0] if others and not problem else None
    if same and _leads(row):
        _hand_over(row, same)
    return problem, same


def _leads(row: InferenceInstance) -> bool:
    return not row.problem and not row.same_as_id


def _hand_over(row: InferenceInstance, leader: InferenceInstance) -> None:
    """This Mac has the model too from now on: it takes the rules and the specialized names that it did not have."""
    config = leader.server_config or {}
    given = {name: row.server_config[name] for name in RULES if row.server_config.get(name) and not config.get(name)}
    if given:
        leader.server_config = {**config, **given}
        leader.save(update_fields=["server_config"])


def has_same_files(folder: str, row: InferenceInstance) -> bool:
    """This Mac has the files of this model of a helper."""
    return row.model_name == folder and fingerprints(InferenceInstance(model_name=folder)) == (row.facts["files"], row.facts["template"])


def _renamed(row: InferenceInstance, leaders: dict[int, InferenceInstance]) -> list[InferenceInstance]:
    """The leader of this copy, when it has another name since: the copy does not know it yet."""
    leader = leaders.get(row.elsewhere.get("copy_of"))
    return [leader] if leader and copies.is_late(row, leader) and not _IDENTITY & set(what_differs(row, leader)) else []


def _copy(row: InferenceInstance, others: list[InferenceInstance]) -> dict[str, Any]:
    """Whose settings this model follows. At first, it keeps its own: the user decides."""
    if not others or _IDENTITY & set(what_differs(row, others[0])):
        return {"copy_of": None, "followed": "", "refused": ""}
    leader = others[0]
    is_known = row.elsewhere.get("copy_of") == leader.pk
    return {} if is_known else {"copy_of": leader.pk, "followed": copies.version(leader), "refused": ""}


def what_differs(row: InferenceInstance, other: InferenceInstance) -> list[str]:
    """The settings and files that make two models answer differently."""
    mine, theirs = _to_compare(row), _to_compare(other)
    return [name for name in dict.fromkeys([*mine, *theirs]) if mine.get(name) != theirs.get(name)]


def _difference(row: InferenceInstance, other: InferenceInstance) -> str:
    """Why these two cannot share a name, for the administrator."""
    what = what_differs(row, other)
    if "files" in what:
        what = ["files"]  # Another model: its settings do not matter.
    if not what:
        return ""
    shared = {name.casefold() for name in instance_gateway_aliases(other)}
    names = instance_gateway_aliases(row)
    name = next((name for name in names if name.casefold() in shared), names[0])
    where = other.mac.name if other.mac_id else "this Mac"
    return (
        f"“{name}” is also a model of {where}, and they are not the same: {', '.join(what)}. "
        "It is not used. Rename it, or give both the same files and settings."
    )


def _to_compare(row: InferenceInstance) -> dict[str, Any]:
    files, template = (row.facts["files"], row.facts["template"]) if row.mac_id else fingerprints(row)
    config = row.server_config or {}
    settings = {**config, **(config.get("advanced") or {})}
    return {
        # Without a fingerprint, two models are never the same.
        "files": files or f"unknown {row.pk}", "kind": row.launch_mode, "conversation template": template,
        **{name: json.dumps(value, sort_keys=True) for name, value in settings.items()
           if name not in _FREE and value is not False and value not in (None, "", {}, [])},  # Zero is a choice.
    }


