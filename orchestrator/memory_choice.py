"""Whether a model is all in memory, or its large tables and some experts are on the disk (MLX-298, MLX-299)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from orchestrator.disk_tables import Tables, tables_of
from orchestrator.model_utils import get_model_path

AUTOMATIC, PERFORMANCE, ECONOMY = "automatic", "performance", "economy"
CHOICES = (AUTOMATIC, PERFORMANCE, ECONOMY)
_KEY, _EXPERTS = "memory", "experts_on_disk"


def memory_choice(server_config: dict[str, Any] | None) -> str:
    chosen = ((server_config or {}).get("ops") or {}).get(_KEY)
    return chosen if chosen in CHOICES else AUTOMATIC


def with_memory_choice(server_config: dict[str, Any] | None, choice: str) -> dict[str, Any]:
    config = server_config or {}
    return {**config, "ops": {**(config.get("ops") or {}), _KEY: choice}}


def in_economy(server_config: dict[str, Any] | None, experts: int) -> dict[str, Any]:
    """The options of a model with its tables on the disk, and this many bytes of its experts."""
    config = with_memory_choice(server_config, ECONOMY)
    return {**config, "ops": {**config["ops"], _EXPERTS: experts}}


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
    if memory_choice(server_config) == PERFORMANCE:
        return tables.always_on_disk
    experts = ((server_config or {}).get("ops") or {}).get(_EXPERTS, tables.experts)
    return tables.always_on_disk + tables.can_move + experts


def as_it_runs(instance: Any) -> dict[str, Any] | None:
    """The options of a model, with what is on the disk now when it runs."""
    if instance.status not in ("RUNNING", "LOADING"):
        return instance.server_config
    return as_it_starts(instance)


def as_it_starts(instance: Any) -> dict[str, Any]:
    if not instance.economy:
        return with_memory_choice(instance.server_config, PERFORMANCE)
    return in_economy(instance.server_config, instance.economy.get("experts", 0))
