"""How much memory macOS lets the models use, and what does not fit in it (MLX-171).

Nadir only reads this limit. It never changes it: that needs an administrator, and a
value too high can block the Mac.
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from django.conf import settings

from orchestrator.memory_choice import as_it_runs
from orchestrator.memory_pressure import estimate_instance_footprint_bytes, part_here
from orchestrator.models import InferenceInstance

logger = logging.getLogger(__name__)

_SETTING = "iogpu.wired_limit_mb"
_READ_LIMIT = "import mlx.core as mx; print(mx.device_info()['max_recommended_working_set_size'])"
_READ_TIMEOUT_SECONDS = 15
_RETRY_SECONDS = 300.0
_GB = 1024**3

# Setting of the Mac -> (limit in bytes or None, when it was read).
_limits: dict[int, tuple[int | None, float]] = {}


def limit_setting_mb() -> int | None:
    """The limit chosen by the user of the Mac; 0 when macOS decides, None when unknown."""
    if platform.system() != "Darwin":
        return None
    return _printed_number(["sysctl", "-n", _SETTING])


def gpu_limit_bytes() -> int | None:
    """The real limit, read again only when the setting of the Mac changes."""
    setting = limit_setting_mb()
    if setting is None:
        return None
    limit, read_at = _limits.get(setting, (None, float("-inf")))
    if limit is None and time.monotonic() - read_at > _RETRY_SECONDS:
        # A separate process: MLX would keep the memory it takes in this one.
        limit = _printed_number([sys.executable, "-c", _READ_LIMIT]) or None
        _limits[setting] = (limit, time.monotonic())
    return limit


def _printed_number(command: list[str]) -> int | None:
    try:
        printed = subprocess.check_output(
            command, text=True, encoding="utf-8", stderr=subprocess.DEVNULL, timeout=_READ_TIMEOUT_SECONDS
        )
        return int(printed.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        logger.debug("Unable to read the GPU memory limit", exc_info=True)
        return None


def running_bytes(instances: Iterable[InferenceInstance], *, except_id: int | None = None) -> int:
    """What the models in memory need, without the one that starts again. The parts for other Macs are in it."""
    return sum(part["size"] for part in held_for_others()) + sum(
        int(_need(instance.model_name, as_it_runs(instance), instance.launch_mode) * part_here(instance))
        for instance in instances
        if instance.status in ("RUNNING", "LOADING") and instance.pk != except_id
    )


# The gateway of a helper runs its parts of shared models (MLX-293). The pages are another program: they read a file.


def _held_file() -> Path:
    return Path(settings.NADIR_RUNTIME_STATE_DIR) / "held-for-other-macs"


def tell_held(parts: list[dict[str, Any]]) -> None:
    """``parts``: the ``model`` of each one, its ``layers``, ``of`` how many, and its ``size``."""
    if parts != held_for_others():
        _held_file().parent.mkdir(parents=True, exist_ok=True)
        _held_file().write_text(json.dumps(parts), encoding="utf-8")


def held_for_others() -> list[dict[str, Any]]:
    try:
        held = json.loads(_held_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return held if isinstance(held, list) else []  # A version before this one wrote a number.


def gpu_room_bytes(*, except_id: int | None = None) -> int | None:
    """What a new model can still use under the limit; None when the limit is unknown."""
    limit = gpu_limit_bytes()
    if limit is None:
        return None
    return max(0, limit - running_bytes(InferenceInstance.every.all(), except_id=except_id))


def start_warning(
    model_name: str, server_config: dict[str, Any] | None, launch_mode: str, *, limit: int | None, used: int,
    part: float = 1,
) -> str:
    """What to tell before a start when the limit would be passed. The sizes are estimates."""
    if limit is None:
        return ""
    needed = int(_need(model_name, server_config, launch_mode) * part)
    if needed + used <= limit:
        return ""
    others = f", and those already running need about {_gigabytes(used)}" if used else ""
    return (
        f"It needs about {_gigabytes(needed)}. Models can use {_gigabytes(limit)} at most on this Mac{others}. "
        "It may not start, or stop during an answer."
    )


def instance_start_warning(instance: InferenceInstance) -> str:
    """The same, for one server and the models that run now."""
    limit = gpu_limit_bytes()
    if limit is None:
        return ""
    used = running_bytes(InferenceInstance.every.all(), except_id=instance.pk)
    return start_warning(
        instance.model_name, instance.server_config, instance.launch_mode, limit=limit, used=used, part=part_here(instance))


def limit_summary() -> dict[str, Any]:
    """For the Settings page: the limit, and the setting of the Mac when it is not the default."""
    limit = gpu_limit_bytes()
    return {"limit": _gigabytes(limit) if limit else "", "setting_mb": limit_setting_mb() or 0}


def _need(model_name: str, server_config: dict[str, Any] | None, launch_mode: str) -> int:
    return estimate_instance_footprint_bytes(model_name, server_config, launch_mode=launch_mode)


def _gigabytes(size: int) -> str:
    return f"{size / _GB:.0f} GB"
