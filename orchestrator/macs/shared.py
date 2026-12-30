"""On the main Mac: a model that several Macs run together starts, stops and starts again as one (MLX-294).

``InferenceInstance.shared`` holds the layers of each Mac, the main one first, and the numbers of the links of the
others. The part of this Mac is the process of the row. It ends with the roads, so its end stops the other Macs too.
"""

from __future__ import annotations

import contextlib
import subprocess
from typing import IO

from mlx_orchestrator.paths import python_executable
from mlx_orchestrator.version import nadir_version
from orchestrator.macs import orders
from orchestrator.macs.engines import fingerprints
from orchestrator.macs.identity import LinkError
from orchestrator.macs.part import Helper, Job
from orchestrator.macs.parts import Part, settings_for_all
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
    command, env = part_command(row.model_name, row.port, config, layers)
    files, template = fingerprints(row)
    helpers = []
    for rank, there in enumerate(_elsewhere(row), 1):
        port = orders.ask_part(there, Part(
            parts=layers, rank=rank, files=files, template=template, version=nadir_version(), config=config))
        helpers.append(Helper(host=there.mac.address, port=port, certificate=there.mac.certificate))
    job = Job(command=command, log=log.name, rank=0, macs=len(layers), helpers=helpers)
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
    for there in _on_macs(row).values():
        try:
            if problem := orders.ask_end_of_part(there):
                reasons.append(f"{there.mac.name}: {problem}")
        except LinkError as silence:
            reasons.append(str(silence))
    return next(iter(reasons), "")


def macs_away(row: InferenceInstance) -> list[str]:
    """Those that this model waits for."""
    numbers = row.shared.get("macs", [])
    links = {link.pk: link for link in MacLink.objects.filter(pk__in=numbers)}
    return [
        links[number].name if number in links else "a Mac that is no longer linked"
        for number in numbers if not (number in links and links[number].is_here and links[number].may_manage)
    ]


def _elsewhere(row: InferenceInstance) -> list[InferenceInstance]:
    """The same model on the other Macs, in the order of their parts."""
    found = _on_macs(row)
    if len(found) != len(row.shared["macs"]):
        raise ValueError("One of the Macs that share this model is no longer linked, or no longer has it.")
    return [found[number] for number in row.shared["macs"]]


def _on_macs(row: InferenceInstance) -> dict[int, InferenceInstance]:
    rows = InferenceInstance.anywhere.select_related("mac").filter(model_name=row.model_name, mac__in=row.shared["macs"])
    return {there.mac_id: there for there in rows}
