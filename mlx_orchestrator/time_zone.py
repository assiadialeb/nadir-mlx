"""The time zone chosen in the settings of the Mac: days, months and budgets follow it (MLX-207)."""

from __future__ import annotations

from pathlib import Path
from zoneinfo import ZoneInfo

_CHOSEN = Path("/etc/localtime")
_OTHERWISE = "Europe/Paris"


def time_zone_of_this_mac(chosen: Path = _CHOSEN) -> str:
    """macOS keeps the choice as a link to a file such as ``…/zoneinfo/Europe/Paris``."""
    name = str(chosen.resolve()).rpartition("/zoneinfo/")[2]
    try:
        ZoneInfo(name)
    except (OSError, ValueError):
        return _OTHERWISE
    return name
