"""What a Mac does now, for the Macs page (MLX-228)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from django.conf import settings
from pydantic import BaseModel, NonNegativeInt

from orchestrator.gateway.upstream_concurrency import all_requests_in_progress
from orchestrator.gpu_memory import running_bytes
from orchestrator.macs.parts import held_bytes
from orchestrator.models import InferenceInstance
from orchestrator.prompt_cache import host_total_bytes

_total_bytes = lru_cache(maxsize=1)(host_total_bytes)


class Load(BaseModel):
    requests: NonNegativeInt = 0
    # What the models in memory need, and the memory of the Mac, in bytes.
    used: NonNegativeInt = 0
    total: NonNegativeInt = 0


def my_load() -> dict[str, Any]:
    """In the gateway."""
    load = _load(all_requests_in_progress())
    return load.model_copy(update={"used": load.used + held_bytes()}).model_dump()


def _load(requests: int) -> Load:
    return Load(requests=requests, used=running_bytes(InferenceInstance.every.all()), total=_total_bytes() or 0)


# A page cannot see the memory of the gateway: the main one writes its number in a file.


def _file() -> Path:
    return Path(settings.NADIR_RUNTIME_STATE_DIR) / "requests-in-progress"


def tell_requests(before: int | None) -> int:
    """``before``: what was told the last time."""
    count = all_requests_in_progress()
    if count != before:
        _file().parent.mkdir(parents=True, exist_ok=True)
        _file().write_text(str(count), encoding="utf-8")
    return count


def load_of_this_mac() -> Load:
    """In a page."""
    try:
        requests = int(_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        requests = 0
    return _load(requests)
