"""On the main Mac: a model that several Macs run together starts, stops and starts again as one (MLX-294).

``InferenceInstance.shared`` holds the layers of each Mac, the main one first, and the numbers of the links of the
others. The part of this Mac is the process of the row. It ends with the roads, so its end stops the other Macs too.
"""

from __future__ import annotations

import contextlib
import subprocess
from dataclasses import dataclass
from math import ceil
from typing import IO

from mlx_orchestrator.paths import python_executable
from mlx_orchestrator.version import nadir_version
from orchestrator.macs import orders, rdma
from orchestrator.macs.engines import has_same_files, part_fingerprint
from orchestrator.macs.files import Wanted, missing_bytes, origin_of
from orchestrator.macs.identity import LinkError
from orchestrator.macs.part import Helper, Job
from orchestrator.macs.parts import Part, settings_for_all
from orchestrator.macs.place import Download, Place
from orchestrator.model_utils import get_folder_name
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.server_manager import part_command


def launch(row: InferenceInstance, log: IO[str]) -> subprocess.Popen[str]:
    """Start the part of each Mac, this one last.

    Raises:
        LinkError, ValueError: one of them cannot, with the reason for the user.
    """
    if row.launch_mode != "TEXT":
        raise ValueError("Only a model in Text mode can be shared between Macs.")
    layers, config = row.shared["parts"], settings_for_all(row.server_config or {})
    macs = _helpers(row)
    # Without its cable, the same parts work one after the other: every Mac has all the files.
    direct = rdma.road_to(macs[0]) if is_direct(row) else None
    command, env = part_command(row.model_name, row.port, config, layers, direct is not None)
    helpers = []
    for rank, mac in enumerate(macs, 1):
        port = orders.ask_part(mac, Part(
            model=row.model_name, parts=layers, rank=rank, direct=direct is not None, port=direct.there if direct else "",
            files=part_fingerprint(row.model_name, layers, rank, direct is not None), version=nadir_version(), config=config))
        helpers.append(Helper(host=direct.address if direct else mac.address, port=port, certificate=mac.certificate))
    job = Job(command=command, log=log.name, rank=0, macs=len(layers), helpers=helpers, rdma=direct.here if direct else "")
    program = subprocess.Popen(
        # Nadir knows the process of a model by its port.
        [python_executable(), "-m", "orchestrator.macs.part", "--port", str(row.port)], env=env, text=True,
        start_new_session=True, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
    )
    with contextlib.suppress(BrokenPipeError), program.stdin as order:  # Already over: its log tells why.
        order.write(job.model_dump_json() + "\n")
    return program


def end_after(row: InferenceInstance, error: Exception) -> str:
    """After a failed start: free the memory of the other Macs. Says which one failed and why, if it was not this one."""
    reasons = [str(error)] if isinstance(error, (LinkError, ValueError)) else []
    for mac in _known(row).values():
        try:
            if problem := orders.ask_end_of_part(mac, row.model_name):
                reasons.append(f"{mac.name}: {problem}")
        except LinkError as silence:
            reasons.append(str(silence))
    return next(iter(reasons), "")


@dataclass(frozen=True)
class Wait:
    """A Mac that a shared model waits for. ``why``: ``gone``, ``away``, ``downloading``, or ``files``, to download again."""

    mac: str
    why: str
    rank: int
    error: str = ""
    size: int = 0  # Bytes to download.

    @property
    def gb(self) -> int:
        return ceil(self.size / 1000**3)


def waits(row: InferenceInstance) -> list[Wait]:
    known = _known(row)
    found = (_wait(row, rank, known.get(number)) for rank, number in enumerate(row.shared.get("macs", []), 1))
    return [wait for wait in found if wait]


def _wait(row: InferenceInstance, rank: int, mac: MacLink | None) -> Wait | None:
    if mac is None:
        return Wait("a Mac that is no longer linked", "gone", rank)
    if not (mac.is_here and mac.may_manage):
        return Wait(mac.name, "away", rank)
    size = to_download(row.model_name, row.shared["parts"], rank, mac, is_direct(row))
    if not size:
        return None
    for download in Place.model_validate(mac.place).downloads:
        if get_folder_name(download.repo_id) == row.model_name:
            is_working = download.status == "DOWNLOADING"
            return Wait(mac.name, "downloading" if is_working else "files", rank, download.error, size)
    return Wait(mac.name, "files", rank, size=size)


def is_direct(row: InferenceInstance) -> bool:
    return bool(row.shared.get("direct"))


def to_download(model: str, layers: list[int], rank: int, mac: MacLink, direct: bool = False) -> int:
    """The bytes that this Mac still needs for this part."""
    whole = InferenceInstance.anywhere.filter(mac=mac, model_name=model).first()
    if whole and has_same_files(model, whole):
        return 0
    return missing_bytes(model, layers, rank, Place.model_validate(mac.place).kept.get(model), direct)


def ask_files(model: str, layers: list[int], rank: int, mac: MacLink, direct: bool = False) -> None:
    """
    Raises:
        LinkError, ValueError: refused, with the reason for the user.
    """
    if (origin := origin_of(model)) is None:
        raise ValueError(f"Nadir does not know where {model} comes from. Install it on {mac.name} from Discover.")
    orders.ask_files(mac, Wanted(parts=layers, rank=rank, direct=direct, repo_id=origin[0], revision=origin[1]))
    # Until this Mac says it, two seconds later.
    others = [download for download in mac.place.get("downloads", []) if download["repo_id"] != origin[0]]
    mac.place["downloads"] = [Download(repo_id=origin[0], status="DOWNLOADING").model_dump(), *others]
    MacLink.objects.filter(pk=mac.pk).update(place=mac.place)


def _helpers(row: InferenceInstance) -> list[MacLink]:
    """In the order of their parts."""
    known = _known(row)
    if len(known) != len(row.shared["macs"]):
        raise ValueError("One of the Macs that share this model is no longer linked.")
    return [known[number] for number in row.shared["macs"]]


def _known(row: InferenceInstance) -> dict[int, MacLink]:
    return MacLink.objects.in_bulk(row.shared.get("macs", []))
