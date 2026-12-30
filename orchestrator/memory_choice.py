"""Whether the very large tables of a model are in memory or on the disk (MLX-298)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from orchestrator.disk_tables import Tables, tables_of
from orchestrator.model_utils import get_model_path

AUTOMATIC, PERFORMANCE, ECONOMY = "automatic", "performance", "economy"
CHOICES = (AUTOMATIC, PERFORMANCE, ECONOMY)
_KEY = "memory"


def memory_choice(server_config: dict[str, Any] | None) -> str:
    chosen = ((server_config or {}).get("ops") or {}).get(_KEY)
    return chosen if chosen in CHOICES else AUTOMATIC


def with_memory_choice(server_config: dict[str, Any] | None, choice: str) -> dict[str, Any]:
    config = server_config or {}
    return {**config, "ops": {**(config.get("ops") or {}), _KEY: choice}}


def keep_memory_choice(server_config: dict[str, Any], before: dict[str, Any] | None) -> dict[str, Any]:
    """The options of a model do not send it."""
    is_known = _KEY in (server_config.get("ops") or {}) or _KEY not in ((before or {}).get("ops") or {})
    return server_config if is_known else with_memory_choice(server_config, memory_choice(before))


def model_tables(model_name: str, launch_mode: str) -> Tables:
    """Only mlx-vlm can leave them on the disk."""
    if launch_mode != "MULTIMODAL":
        return Tables()
    try:
        return tables_of(Path(get_model_path(model_name)))
    except ValueError:
        return Tables()


def bytes_on_disk(model_name: str, server_config: dict[str, Any] | None, launch_mode: str) -> int:
    """What does not enter the memory. In Automatic, a model can start at its smallest."""
    tables = model_tables(model_name, launch_mode)
    return tables.always_on_disk + (0 if memory_choice(server_config) == PERFORMANCE else tables.can_move)


def as_it_runs(instance: Any) -> dict[str, Any] | None:
    """The options of a model, with the place where its tables are now when it runs."""
    if instance.status not in ("RUNNING", "LOADING"):
        return instance.server_config
    return with_memory_choice(instance.server_config, ECONOMY if instance.economy else PERFORMANCE)
