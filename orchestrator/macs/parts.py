"""On a helper: its parts of the models that several Macs share (MLX-293).

The gateway keeps them, like the port of the link. They end with it, with the link, or with the main Mac.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, PositiveInt, model_validator

from mlx_orchestrator.paths import python_executable
from mlx_orchestrator.version import nadir_version
from orchestrator.audio_models import read_config
from orchestrator.gpu_memory import gpu_room_bytes, tell_held
from orchestrator.macs import copies
from orchestrator.macs.engines import fingerprints
from orchestrator.macs.part import Job
from orchestrator.macs.split import part_bytes, read_weights
from orchestrator.model_utils import resolve_log_file_path, resolve_model_dir
from orchestrator.models import InferenceInstance
from orchestrator.prompt_cache import resolve_prompt_cache_cli_flags
from orchestrator.server_manager import part_command
from orchestrator.start_failure import explain

_GB = 1000**3
_MOST_MACS = 8
_SECONDS_TO_STOP = 6
# The engines work on the same requests in step: these must be the same, whatever the memory of each Mac.
_IN_STEP = ("decode_concurrency", "prompt_concurrency", "prefill_step_size")


class Part(BaseModel):
    """What the main Mac asks: no path, no command and no address."""

    # Layers of each Mac, the main one first.
    parts: list[PositiveInt] = Field(min_length=2, max_length=_MOST_MACS)
    # Which one is for this Mac.
    rank: PositiveInt
    files: str
    template: str
    version: str
    config: dict[str, Any]

    @model_validator(mode="after")
    def _is_one_of_them(self) -> Part:
        if self.rank >= len(self.parts):
            raise ValueError("There is no such part.")
        return self


@dataclass(frozen=True)
class _Running:
    program: subprocess.Popen[str]
    log: Path
    held: dict[str, Any]


_running: dict[int, _Running] = {}
_lock = threading.Lock()


def settings_for_all(config: dict[str, Any]) -> dict[str, Any]:
    """On the main Mac: the settings of the model that every Mac uses, its own included."""
    shared, own = copies.shared_settings(config), config.get("advanced") or {}
    in_step = {name: own[name] for name in _IN_STEP if own.get(name) is not None}
    in_step["prompt_cache_size"] = resolve_prompt_cache_cli_flags({**own, "prompt_cache_bytes": None})["prompt-cache-size"]
    return {**shared, "advanced": {**shared.get("advanced", {}), **in_step}}


def start(row: InferenceInstance, asked: Part, config: dict[str, Any], main_certificate: str) -> int:
    """The port where this Mac waits for the main one. A part of the same model that was there is replaced.

    Raises:
        ValueError, RuntimeError: refused, with the reason for the user.
    """
    with _lock:
        _end(row.pk)
        size = _checked_size(row, asked)
        command, env = part_command(row.model_name, row.port, config, asked.parts)
        log = resolve_log_file_path(f"{row.model_name}-part", row.port)
        log.parent.mkdir(parents=True, exist_ok=True)
        job = Job(command=command, log=str(log), rank=asked.rank, macs=len(asked.parts), main=main_certificate)
        with log.open("w", encoding="utf-8") as errors:
            program = subprocess.Popen(
                [python_executable(), "-m", "orchestrator.macs.part"], env=env, text=True, start_new_session=True,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
            )
        _running[row.pk] = _Running(program, log, {
            "row": row.pk, "model": row.model_name, "layers": asked.parts[asked.rank], "of": sum(asked.parts), "size": size})
        tell_memory()
        try:
            program.stdin.write(job.model_dump_json() + "\n")
            program.stdin.flush()
            return int(program.stdout.readline())
        except (OSError, ValueError) as error:
            _end(row.pk)
            raise RuntimeError("Its part did not start. The log of this Mac tells why.") from error


def _checked_size(row: InferenceInstance, asked: Part) -> int:
    if asked.version != nadir_version():
        raise ValueError(f"To share a model, all the Macs need the same version of Nadir. This one has {nadir_version()}.")
    if "" in (asked.files, asked.template) or fingerprints(row) != (asked.files, asked.template):
        raise ValueError("This Mac does not have the same files of the model.")
    folder = resolve_model_dir(row.model_name)
    if read_config(folder).get("model_file"):
        raise ValueError("A model that needs its own Python code cannot be shared.")
    weights = read_weights(folder)
    if sum(asked.parts) != len(weights.layers):
        raise ValueError(f"This model has {len(weights.layers)} layers.")
    size, room = part_bytes(weights, asked.parts, asked.rank), gpu_room_bytes()
    if room is not None and size > room:
        raise ValueError(f"Its part needs {size / _GB:.0f} GB, and this Mac has {room / _GB:.0f} GB for it.")
    return size


def stop(number: int) -> dict[str, str]:
    """Tells why its engine had already stopped, if it did."""
    with _lock:
        return {"problem": _end(number)}


def stop_all() -> None:
    with _lock:
        for number in list(_running):
            _end(number)


def _end(number: int) -> str:
    if (part := _running.pop(number, None)) is None:
        return ""
    has_failed = part.program.poll() == 1
    with contextlib.suppress(OSError):  # Already over.
        part.program.stdin.close()
    try:
        part.program.wait(_SECONDS_TO_STOP)
    except subprocess.TimeoutExpired:
        os.killpg(part.program.pid, signal.SIGKILL)
        part.program.wait()
    part.program.stdout.close()
    tell_memory()
    return _why(part.log) if has_failed else ""


def _why(log: Path) -> str:
    failure = explain(log)
    return failure.title if failure.kind != "other" else failure.line or "Its engine stopped."


def tell_memory() -> None:
    """The pages of this Mac count what its parts take."""
    tell_held([part.held for part in list(_running.values()) if part.program.poll() is None])
