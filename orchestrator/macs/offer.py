"""On the main Mac: offer to share a model that is too large for it, and show the part of each Mac (MLX-295)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from orchestrator.audio_models import read_config
from orchestrator.gpu_memory import gpu_limit_bytes, gpu_room_bytes
from orchestrator.instance_background import restart_instance_in_background
from orchestrator.lifecycle_selectors import is_manual_lifecycle
from orchestrator.mac_model_fit import load_mac_hardware_profile, memory_speed
from orchestrator.macs import links, split
from orchestrator.macs.engines import has_same_files
from orchestrator.macs.place import Place, add_to_list, macs_to_install_on
from orchestrator.macs.shared import macs_away
from orchestrator.memory_pressure import DISK_TO_RUNTIME_FACTOR, estimate_instance_footprint
from orchestrator.model_utils import resolve_model_dir
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.server_manager import stop_instance, update_stopped_instance

Row = dict[str, Any]

_GB = 1024**3
_CHAT = ("TEXT", "MULTIMODAL")
CHANGED = "What the Macs can hold has changed. Look at the parts again."


@dataclass(frozen=True)
class Piece:
    """The part of one Mac. ``link`` is None for this one."""

    name: str
    layers: int
    size: int
    percent: float
    color_class: str
    link: MacLink | None = None
    room: int = 0
    state: str = ""
    dot_class: str = ""

    @property
    def gb(self) -> int:
        return round(self.size / _GB)

    @property
    def room_gb(self) -> int:
        return self.room // _GB


@dataclass(frozen=True)
class Offer:
    """``state``: ``share``, ``add`` (files are missing), ``busy`` (other models take the memory), or ``cannot``."""

    state: str
    needs: int
    gives: int
    pieces: tuple[Piece, ...] = ()
    missing: MacLink | None = None
    slow: str = ""
    loses_images: bool = False
    comes_back: bool = True
    part: float = 1  # Of the memory of the whole model, on this Mac.

    @property
    def layers(self) -> list[int]:
        return [piece.layers for piece in self.pieces]

    @property
    def macs(self) -> list[int]:
        return [piece.link.pk for piece in self.pieces[1:]]

    @property
    def names(self) -> str:
        return " and ".join(piece.name for piece in self.pieces)

    @property
    def free_disk(self) -> int:
        return (self.missing.place.get("free_disk") or 0) // _GB


@dataclass(frozen=True)
class _Need:
    weights: split.Weights
    text: int  # Bytes of the texts in progress, for the whole model.

    def size(self, layers: Sequence[int], rank: int) -> int:
        text = self.text * layers[rank] // max(1, len(self.weights.layers))
        return int((split.part_bytes(self.weights, layers, rank) + text) * DISK_TO_RUNTIME_FACTOR)


def add_offers(rows: list[Row], user: Any) -> None:
    """Tell each model that is too large for this Mac what the linked Macs can do."""
    limit, helpers = gpu_limit_bytes(), macs_to_install_on(user)
    if limit is None or not helpers:
        return
    for row in rows:
        here = next((place for place in row["places"] if not place["mac"]), None)
        if here and not here["is_enabled"] and not row.get("pieces") and (offer := _offer(here, limit, helpers)):
            row["offer"], row["offer_here"] = offer, here


def _offer(here: Row, limit: int, helpers: list[MacLink]) -> Offer | None:
    name, instance, mode = here["model"], here["instance"], here["mode"]
    if mode not in _CHAT:
        return None
    config = (instance.server_config if instance else json.loads(here["settings"] or "{}")) or {}
    whole = estimate_instance_footprint(name, config, launch_mode="TEXT").total_bytes  # The only mode that can be shared.
    if whole <= limit:
        return None
    offer = Offer(
        "cannot", needs=round(whole / _GB), gives=limit // _GB, loses_images=mode == "MULTIMODAL",
        comes_back=not is_manual_lifecycle(config),
    )
    folder = resolve_model_dir(name)
    if not split.can_be_cut(read_config(folder)):
        return offer
    need, macs = _need(name, config), _candidates(name, helpers)
    if any(room >= whole for _link, room, _capacity, _has_files in macs):
        return None  # One of them can run it alone.
    main = gpu_room_bytes(except_id=instance.pk if instance else None) or 0
    ready = [(link, room) for link, room, _capacity, has_files in macs if has_files]
    if pieces := _pieces(need, main, ready):
        return replace(offer, state="share", pieces=pieces, slow=_slow_link(pieces), part=pieces[0].size / whole)
    if pieces := _pieces(need, main, [(link, room) for link, room, *_ in macs]):
        having = [link for link, _room in ready]
        return replace(offer, state="add", pieces=pieces, missing=next(
            piece.link for piece in pieces[1:] if piece.link not in having))
    if pieces := _pieces(need, limit, [(link, capacity) for link, _room, capacity, _has_files in macs]):
        return replace(offer, state="busy", pieces=pieces)
    return None


def _candidates(name: str, helpers: list[MacLink]) -> list[tuple[MacLink, int, int, bool]]:
    """The free memory of each Mac, all its memory, and whether it has the files. Without those that have other files."""
    rows = {row.mac_id: row for row in InferenceInstance.anywhere.filter(model_name=name, mac__in=helpers)}
    found = []
    for link in helpers:
        place, row = Place.model_validate(link.place), rows.get(link.pk)
        if link.is_aside or place.room is None or place.speed is None or (row and not has_same_files(name, row)):
            continue
        found.append((link, place.room, place.gpu_memory or place.room, row is not None))
    return found


def _need(name: str, config: Row) -> _Need:
    estimate = estimate_instance_footprint(name, config, launch_mode="TEXT")
    folder = resolve_model_dir(name)
    changed = folder.stat().st_mtime_ns if folder.is_dir() else 0
    return _Need(_weights(folder, changed), estimate.kv_bytes + estimate.prompt_cache_bytes)


@lru_cache(maxsize=32)
def _weights(folder: Path, _changed: int) -> split.Weights:
    return split.read_weights(folder)


def _pieces(need: _Need, main: int, helpers: list[tuple[MacLink, int]]) -> tuple[Piece, ...]:
    """The parts that Nadir chooses. Nothing: these Macs are too small, even together."""
    rooms = {"": main, **{str(link.pk): room for link, room in helpers}}
    speeds = {"": memory_speed(load_mac_hardware_profile().chip_label) or 1, **{
        str(link.pk): link.place["speed"] for link, _room in helpers}}
    macs = [split.Mac(name, int(room / DISK_TO_RUNTIME_FACTOR), speeds[name]) for name, room in rooms.items()]
    try:
        parts = split.share(need.weights, need.text, macs)
    except ValueError:
        return ()
    known = {str(link.pk): link for link, _room in helpers}
    pieces = _shown(need, [part.layers for part in parts], [known.get(part.mac.name) for part in parts])
    return tuple(replace(piece, room=rooms[part.mac.name]) for piece, part in zip(pieces, parts, strict=True))


def _shown(need: _Need, layers: list[int], macs: Sequence[MacLink | None]) -> list[Piece]:
    sizes = [need.size(layers, rank) for rank in range(len(layers))]
    return [
        Piece(link.name if link else "This Mac" if not rank else "A Mac that is no longer linked", layers[rank], sizes[rank],
              100 * sizes[rank] / max(1, sum(sizes)), f"part-{rank + 1}", link)
        for rank, link in enumerate(macs)
    ]


def _slow_link(pieces: Sequence[Piece]) -> str:
    return next(filter(None, (links.slow_link(piece.link) for piece in pieces[1:])), "")


# --- Shared ---


def tell_shared(row: Row) -> None:
    """The Macs of a shared model, and the one that it waits for."""
    model = row["instance"]
    away = macs_away(model)
    row["pieces"] = _states(model)
    row["has_lost_a_mac"] = any(piece.link is None for piece in row["pieces"][1:])
    if away and model.status == "FAILED" and model.desired_state == model.DESIRED_STATE_RUNNING and not is_manual_lifecycle(
            model.server_config):
        row.update(waits_for=" and ".join(away), state=f"Waits for {' and '.join(away)}", dot="busy", dot_class="dot--busy",
                   is_enabled=True)


def _states(model: InferenceInstance) -> list[Piece]:
    known = MacLink.objects.in_bulk(model.shared["macs"])
    pieces = _shown(
        _need(model.model_name, model.server_config or {}), model.shared["parts"],
        [None, *(known.get(number) for number in model.shared["macs"])])
    state, dot = {"RUNNING": ("Runs its part", "dot--ready"), "LOADING": ("Starting…", "dot--busy")}.get(
        model.status, ("Ready to start", "dot--stopped"))
    return [
        replace(piece, state="Does not answer", dot_class="dot--failed") if rank and not _is_here(piece.link)
        else replace(piece, state=state, dot_class=dot)
        for rank, piece in enumerate(pieces)
    ]


def _is_here(link: MacLink | None) -> bool:
    return bool(link and link.is_here and link.may_manage)


def share(user: Any, given: Row) -> InferenceInstance:
    """Do what the window showed, then start. ``given``: ``instance``, ``model``, ``mode``, ``settings``, ``layers``, ``macs``.

    Raises:
        ValueError: the Macs cannot do it any more, with the reason for the user.
        InstanceSlotBusy: a start or stop is in progress.
    """
    limit, row = gpu_limit_bytes(), given["instance"]
    if row and (row.shared or row.status in ("RUNNING", "LOADING")):
        raise ValueError(CHANGED)
    offer = _offer(given, limit, macs_to_install_on(user)) if limit else None
    if offer is None or (offer.state, offer.layers, offer.macs) != ("share", given["layers"], given["macs"]):
        raise ValueError(CHANGED)
    if row is None:
        row = add_to_list(given["model"], "TEXT", json.loads(given["settings"] or "{}"))
    before = row.launch_mode
    if before != "TEXT":
        row = update_stopped_instance(row, launch_mode="TEXT", server_config=row.server_config)
    row.shared = {"parts": offer.layers, "macs": offer.macs, "mode": before, "part": offer.part}
    row.save(update_fields=["shared"])
    restart_instance_in_background(row)
    return row


def stop_sharing(row: InferenceInstance) -> None:
    """The model is off afterwards, and it is again what it was.

    Raises:
        InstanceSlotBusy, RuntimeError: it could not stop.
    """
    stop_instance(row, desired_state=InferenceInstance.DESIRED_STATE_STOPPED)
    mode, row.shared = row.shared.get("mode", "TEXT"), {}
    row.save(update_fields=["shared"])
    if mode != row.launch_mode:
        update_stopped_instance(row, launch_mode=mode, server_config=row.server_config)
