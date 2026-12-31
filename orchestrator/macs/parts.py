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

from pydantic import BaseModel, Field, field_validator

from mlx_orchestrator.paths import python_executable
from mlx_orchestrator.version import nadir_version
from orchestrator.audio_models import read_config
from orchestrator.gpu_memory import gpu_room_bytes, tell_held
from orchestrator.macs import copies, links, rdma
from orchestrator.macs.engines import part_fingerprint
from orchestrator.macs.files import Cut
from orchestrator.macs.part import Job
from orchestrator.macs.split import part_bytes, read_weights
from orchestrator.model_utils import resolve_log_file_path, resolve_model_dir, validate_model_folder_name
from orchestrator.prompt_cache import resolve_prompt_cache_cli_flags
from orchestrator.server_manager import get_free_port, part_command
from orchestrator.start_failure import explain

_GB = 1000**3
_SECONDS_TO_STOP = 6
# The engines work on the same requests in step: these must be the same, whatever the memory of each Mac.
_IN_STEP = ("decode_concurrency", "prompt_concurrency", "prefill_step_size")


class Model(BaseModel):
    """The name of a folder, never a path."""

    model: str = Field(max_length=255)

    _has_good_name = field_validator("model")(validate_model_folder_name)


class Part(Cut, Model):
    """What the main Mac asks: no path, no command and no address."""

    files: str
    # The port of this Mac for the direct cable.
    port: str = Field(default="", max_length=40)
    version: str
    config: dict[str, Any]


@dataclass(frozen=True)
class _Running:
    program: subprocess.Popen[str]
    log: Path
    held: dict[str, Any]


# By model. This Mac can have only some of its files, so the model can be in none of its lists.
_running: dict[str, _Running] = {}
_lock = threading.Lock()


def settings_for_all(config: dict[str, Any]) -> dict[str, Any]:
    """On the main Mac: the settings of the model that every Mac uses, its own included."""
    shared, own = copies.shared_settings(config), config.get("advanced") or {}
    in_step = {name: own[name] for name in _IN_STEP if own.get(name) is not None}
    in_step["prompt_cache_size"] = resolve_prompt_cache_cli_flags({**own, "prompt_cache_bytes": None})["prompt-cache-size"]
    return {**shared, "advanced": {**shared.get("advanced", {}), **in_step}}


def start(asked: Part, config: dict[str, Any], main_certificate: str) -> int:
    """The port where this Mac waits for the main one. A part of the same model that was there is replaced.

    Raises:
        ValueError, RuntimeError: refused, with the reason for the user.
    """
    with _lock:
        _end(asked.model)
        size = _checked_size(asked)
        # The engine asks for a port, but only the one of the main Mac listens.
        command, env = part_command(asked.model, get_free_port(), config, asked.parts, asked.direct)
        log = log_of(asked.model)
        log.parent.mkdir(parents=True, exist_ok=True)
        job = Job(command=command, log=str(log), rank=asked.rank, macs=len(asked.parts), main=main_certificate, rdma=asked.port)
        with log.open("w", encoding="utf-8") as errors:
            program = subprocess.Popen(
                [python_executable(), "-m", "orchestrator.macs.part"], env=env, text=True, start_new_session=True,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
            )
        _running[asked.model] = _Running(program, log, {
            "model": asked.model, "layers": asked.parts[asked.rank], "of": sum(asked.parts), "size": size})
        tell_memory()
        try:
            program.stdin.write(job.model_dump_json() + "\n")
            program.stdin.flush()
            return int(program.stdout.readline())
        except (OSError, ValueError) as error:
            _end(asked.model)
            raise RuntimeError("Its part did not start. The log of this Mac tells why.") from error


def log_of(model: str) -> Path:
    return resolve_log_file_path(model, 1).with_name(f"{model}_part.log")


def _checked_size(asked: Part) -> int:
    if asked.version != nadir_version():
        raise ValueError(f"To share a model, all the Macs need the same version of Nadir. This one has {nadir_version()}.")
    if not asked.files or part_fingerprint(asked.model, asked.parts, asked.rank, asked.direct) != asked.files:
        raise ValueError("This Mac does not have the same files of the model.")
    if asked.direct and not (links.may_be_direct() and asked.port in rdma.ready()):
        raise ValueError(f"The direct cable cannot be used: {rdma.missing() or 'this Mac does not allow it'}.")
    folder = resolve_model_dir(asked.model)
    if read_config(folder).get("model_file"):
        raise ValueError("A model that needs its own Python code cannot be shared.")
    weights = read_weights(folder)
    if sum(asked.parts) != len(weights.layers):
        raise ValueError(f"This model has {len(weights.layers)} layers.")
    size, room = part_bytes(weights, asked.parts, asked.rank), gpu_room_bytes()
    if room is not None and size > room:
        raise ValueError(f"Its part needs {size / _GB:.0f} GB, and this Mac has {room / _GB:.0f} GB for it.")
    return size


def stop(model: str) -> dict[str, str]:
    """Tells why its engine had already stopped, if it did."""
    with _lock:
        return {"problem": _end(model)}


def stop_all() -> None:
    with _lock:
        for model in list(_running):
            _end(model)


def _end(model: str) -> str:
    if (part := _running.pop(model, None)) is None:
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
