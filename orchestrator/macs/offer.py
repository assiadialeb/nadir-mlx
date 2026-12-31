"""On the main Mac: offer to share a model that is too large for it, and show the part of each Mac (MLX-295)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from math import ceil
from pathlib import Path
from typing import Any

from mlx_orchestrator.version import nadir_version
from orchestrator.audio_models import read_config
from orchestrator.gpu_memory import gpu_limit_bytes, gpu_room_bytes
from orchestrator.instance_background import restart_instance_in_background
from orchestrator.lifecycle_selectors import is_manual_lifecycle
from orchestrator.mac_model_fit import load_mac_hardware_profile, memory_speed
from orchestrator.macs import links, rdma, split
from orchestrator.macs.engines import has_same_files
from orchestrator.macs.files import origin_of
from orchestrator.macs.place import Place, add_to_list, macs_to_install_on
from orchestrator.macs.shared import Wait, ask_files, is_direct, to_download, waits
from orchestrator.memory_pressure import DISK_TO_RUNTIME_FACTOR, estimate_instance_footprint
from orchestrator.model_utils import resolve_model_dir
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.server_manager import stop_instance, update_stopped_instance

Row = dict[str, Any]

_GB = 1024**3
_DISK_GB = 1000**3  # As macOS shows the disk.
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
    download: int = 0  # Bytes of its files that are not there yet.

    @property
    def gb(self) -> int:
        return round(self.size / _GB)

    @property
    def room_gb(self) -> int:
        return self.room // _GB

    @property
    def download_gb(self) -> int:
        return ceil(self.download / _DISK_GB)

    @property
    def free_disk(self) -> int:
        return (self.link.place.get("free_disk") or 0) // _DISK_GB if self.link else 0


@dataclass(frozen=True)
class Offer:
    """``state``: ``share``, ``add`` (files are missing, and Nadir does not know where they are), ``disk`` (no place for
    them), ``update`` (another version of Nadir), ``busy`` (other models take the memory), or ``cannot``.
    """

    state: str
    needs: int
    gives: int
    pieces: tuple[Piece, ...] = ()
    missing: Piece | None = None  # The Mac that prevents it.
    slow: str = ""
    loses_images: bool = False
    comes_back: bool = True
    part: float = 1  # Of the memory of the whole model, on this Mac.
    direct: bool = False  # The Macs work together on each layer, by the direct cable (MLX-297).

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
    def downloads(self) -> list[Piece]:
        return [piece for piece in self.pieces if piece.download]

    @property
    def download_gb(self) -> list[int]:
        return [piece.download_gb for piece in self.pieces[1:]]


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
    if not (split.can_be_cut(read_config(folder)) and split.says_where_layers_are(folder)):
        return offer
    need, macs = _need(name, config), _candidates(name, helpers)
    if any(mac.room >= whole for mac in macs):
        return None  # One of them can run it alone.
    main = gpu_room_bytes(except_id=instance.pk if instance else None) or 0
    # First without any download: as the last time, or with the Macs that have the whole model.
    pieces = _as_before(need, name, main, macs) or _pieces(need, main, [mac for mac in macs if mac.has_files]) or _pieces(
        need, main, macs)
    if pieces:
        together = _together(need, read_config(folder), main, macs, pieces)
        if together and (best := _plan(replace(offer, direct=True), name, together, whole)).state == "share":
            return best
        return _plan(offer, name, pieces, whole)
    if pieces := _pieces(need, limit, [replace(mac, room=mac.capacity) for mac in macs]):
        return replace(offer, state="busy", pieces=pieces)
    return None


def _plan(offer: Offer, name: str, pieces: tuple[Piece, ...], whole: int) -> Offer:
    pieces = _with_downloads(name, pieces, offer.direct)
    state, missing = _what_prevents(name, pieces)
    slow = "" if offer.direct else _slow_link(pieces)
    return replace(offer, state=state, missing=missing, pieces=pieces, slow=slow, part=pieces[0].size / whole)


def _together(need: _Need, config: Row, main: int, macs: list[_Helper], apart: tuple[Piece, ...]) -> tuple[Piece, ...]:
    """This Mac and another one, half of the model each, when the direct cable makes it faster than ``apart``.

    Only with the same chip: a slower one can write almost as fast, but both wait for it to read a long text.
    """
    if not split.can_work_together(config):
        return ()
    count, read = len(need.weights.layers), _read_for_a_word(config, need.weights)
    halves = [count - count // 2, count // 2]
    before = split.seconds_apart(need.weights, [_speed(piece.link) for piece in apart], [piece.layers for piece in apart], read)
    chip = load_mac_hardware_profile().chip_label
    for mac in (mac for mac in macs if mac.link.place.get("chip") == chip):
        pieces = _shown(need, halves, [None, mac.link])
        rooms = (main, mac.room)
        if (all(piece.size <= room for piece, room in zip(pieces, rooms, strict=True)) and rdma.road_to(mac.link)
                and split.seconds_together(need.weights, [_speed(None), _speed(mac.link)], read) < before):
            return tuple(replace(piece, room=room) for piece, room in zip(pieces, rooms, strict=True))
    return ()


def _read_for_a_word(config: Row, weights: split.Weights) -> float:
    """From 0 to 1: a model with experts uses a few of them for each word."""
    text = config.get("text_config") or config
    experts = next((text[name] for name in ("num_experts", "n_routed_experts", "num_local_experts") if text.get(name)), 0)
    if not experts:
        return 1.0
    whole = sum(weights.layers) + weights.shared
    return 1 - weights.experts * (1 - text.get("num_experts_per_tok", experts) / experts) / max(1, whole)


def _speed(link: MacLink | None) -> int:
    return link.place["speed"] if link else memory_speed(load_mac_hardware_profile().chip_label) or 1


def _as_before(need: _Need, name: str, main: int, macs: list[_Helper]) -> tuple[Piece, ...]:
    """The last cut of this model, if its Macs still have their files and enough memory: nothing to download again."""
    kept = {mac: part for mac in macs if (part := Place.model_validate(mac.link.place).kept.get(name)) and not part.direct}
    for layers in {tuple(part.parts) for part in kept.values()}:
        there = {part.rank: mac for mac, part in kept.items() if tuple(part.parts) == layers}
        if set(there) != set(range(1, len(layers))) or sum(layers) != len(need.weights.layers):
            continue
        chosen = [there[rank] for rank in range(1, len(layers))]
        rooms = [main, *(mac.room for mac in chosen)]
        pieces = _shown(need, list(layers), [None, *(mac.link for mac in chosen)])
        if all(piece.size <= room for piece, room in zip(pieces, rooms, strict=True)) and not any(
                to_download(name, list(layers), rank, mac.link) for rank, mac in there.items()):
            return tuple(replace(piece, room=room) for piece, room in zip(pieces, rooms, strict=True))
    return ()


def _with_downloads(name: str, pieces: tuple[Piece, ...], direct: bool) -> tuple[Piece, ...]:
    layers = [piece.layers for piece in pieces]
    return tuple(
        replace(piece, download=to_download(name, layers, rank, piece.link, direct)) if piece.link else piece
        for rank, piece in enumerate(pieces))


def _what_prevents(name: str, pieces: tuple[Piece, ...]) -> tuple[str, Piece | None]:
    """The state of the offer, and the Mac where something is missing."""
    if other := next((piece for piece in pieces[1:] if piece.link.place.get("version") != nadir_version()), None):
        return "update", other
    downloads = [piece for piece in pieces if piece.download]
    if downloads and origin_of(name) is None:
        return "add", downloads[0]
    full = next((piece for piece in downloads if piece.download > (piece.link.place.get("free_disk") or piece.download)), None)
    return ("disk", full) if full else ("share", None)


@dataclass(frozen=True)
class _Helper:
    link: MacLink
    room: int  # Its free memory.
    capacity: int  # All its memory for models.
    has_files: bool  # Of the whole model.


def _candidates(name: str, helpers: list[MacLink]) -> list[_Helper]:
    """Without those that have other files under this name."""
    rows = {row.mac_id: row for row in InferenceInstance.anywhere.filter(model_name=name, mac__in=helpers)}
    found = []
    for link in helpers:
        place, row = Place.model_validate(link.place), rows.get(link.pk)
        if link.is_aside or place.room is None or place.speed is None or (row and not has_same_files(name, row)):
            continue
        found.append(_Helper(link, place.room, place.gpu_memory or place.room, row is not None))
    return found


def _need(name: str, config: Row) -> _Need:
    estimate = estimate_instance_footprint(name, config, launch_mode="TEXT")
    folder = resolve_model_dir(name)
    changed = folder.stat().st_mtime_ns if folder.is_dir() else 0
    return _Need(_weights(folder, changed), estimate.kv_bytes + estimate.prompt_cache_bytes)


@lru_cache(maxsize=32)
def _weights(folder: Path, _changed: int) -> split.Weights:
    return split.read_weights(folder)


def _pieces(need: _Need, main: int, helpers: list[_Helper]) -> tuple[Piece, ...]:
    """The parts that Nadir chooses. Nothing: these Macs are too small, even together."""
    rooms = {"": main, **{str(mac.link.pk): mac.room for mac in helpers}}
    speeds = {"": _speed(None), **{str(mac.link.pk): _speed(mac.link) for mac in helpers}}
    macs = [split.Mac(name, int(room / DISK_TO_RUNTIME_FACTOR), speeds[name]) for name, room in rooms.items()]
    try:
        parts = split.share(need.weights, need.text, macs)
    except ValueError:
        return ()
    known = {str(mac.link.pk): mac.link for mac in helpers}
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
    """The Macs of a shared model, and those that it waits for."""
    model = row["instance"]
    missing = {wait.rank: wait for wait in waits(model)}
    row["pieces"] = _states(model, missing)
    row["waits"] = list(missing.values())
    # Without its cable, its Macs work one after the other.
    row["direct"] = is_direct(model) and any(map(rdma.road_to, MacLink.objects.filter(pk__in=model.shared["macs"])))
    row["comes_back"] = not is_manual_lifecycle(model.server_config)
    is_wanted = model.status == "FAILED" and model.desired_state == model.DESIRED_STATE_RUNNING
    if not missing and is_wanted and (model.server_config.get("ops") or {}).get("waits_for"):
        # Its Macs are ready: the follow-up of the models starts it in less than a minute.
        row.update(state="Starting…", dot="busy", dot_class="dot--busy", is_enabled=True)
    elif missing and is_wanted and row["comes_back"]:
        names = " and ".join(wait.mac for wait in missing.values())
        row.update(waits_for=names, state=f"Waits for {names}", dot="busy", dot_class="dot--busy", is_enabled=True)


def _states(model: InferenceInstance, missing: dict[int, Wait]) -> list[Piece]:
    known = MacLink.objects.in_bulk(model.shared["macs"])
    pieces = _shown(
        _need(model.model_name, model.server_config or {}), model.shared["parts"],
        [None, *(known.get(number) for number in model.shared["macs"])])
    working = {"RUNNING": ("Runs its part", "dot--ready"), "LOADING": ("Starting…", "dot--busy")}.get(
        model.status, ("Ready to start", "dot--stopped"))
    states = [_state_of(missing[rank]) if rank in missing else working for rank in range(len(pieces))]
    return [replace(piece, state=state, dot_class=dot) for piece, (state, dot) in zip(pieces, states, strict=True)]


def _state_of(wait: Wait) -> tuple[str, str]:
    if wait.why == "downloading":
        return "Downloads its part", "dot--busy"
    return "Does not have its files" if wait.why == "files" else "Does not answer", "dot--failed"


def _as_shown(user: Any, given: Row) -> Offer:
    """The offer of now. It must be the one of the window."""
    limit, row = gpu_limit_bytes(), given["instance"]
    is_busy = row is not None and (row.shared or row.status in ("RUNNING", "LOADING"))
    offer = _offer(given, limit, macs_to_install_on(user)) if limit and not is_busy else None
    seen = ("share", given["layers"], given["macs"], given["downloads"], given.get("direct", False))
    if offer is None or (offer.state, offer.layers, offer.macs, offer.download_gb, offer.direct) != seen:
        raise ValueError(CHANGED)
    return offer


def share(user: Any, given: Row) -> InferenceInstance:
    """Do what the window showed: ask for the files that are missing, then start, or wait for them.

    ``given``: ``instance``, ``model``, ``mode``, ``settings``, ``layers``, ``macs``, ``direct``, and
    ``downloads`` in GB.

    Raises:
        LinkError: a Mac refused to download its part.
        ValueError: the Macs cannot do it any more, with the reason for the user.
        InstanceSlotBusy: a start or stop is in progress.
    """
    offer, row = _as_shown(user, given), given["instance"]
    for rank, piece in enumerate(offer.pieces):
        if piece.download:
            ask_files(given["model"], offer.layers, rank, piece.link, offer.direct)
    if row is None:
        row = add_to_list(given["model"], "TEXT", json.loads(given["settings"] or "{}"))
    before = row.launch_mode
    if before != "TEXT":
        row = update_stopped_instance(row, launch_mode="TEXT", server_config=row.server_config)
    row.shared = {"parts": offer.layers, "macs": offer.macs, "mode": before, "part": offer.part}
    if offer.direct:
        row.shared["direct"] = True
    if offer.downloads:
        # The follow-up of the models starts it when the files are there.
        row.status, row.desired_state = (
            ("FAILED", row.DESIRED_STATE_RUNNING) if offer.comes_back else ("STOPPED", row.DESIRED_STATE_STOPPED))
    row.save(update_fields=["shared", "status", "desired_state"])
    if not offer.downloads:
        restart_instance_in_background(row)
    return row


def download_again(row: InferenceInstance) -> list[str]:
    """Ask the Macs that lack files for their part. Returns their names.

    Raises:
        LinkError, ValueError: refused, with the reason for the user.
    """
    macs = MacLink.objects.in_bulk(row.shared.get("macs", []))
    lacking = [wait for wait in waits(row) if wait.why == "files"]
    for wait in lacking:
        ask_files(row.model_name, row.shared["parts"], wait.rank, macs[row.shared["macs"][wait.rank - 1]], is_direct(row))
    return [wait.mac for wait in lacking]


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
