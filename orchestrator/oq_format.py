"""The oQ formats, seen on Hugging Face: `oQ4`, `oQ3.5e`, `oQ4h` (MLX-277).

In an oQ or oQe model each layer has its own number of bits. Its files are ordinary MLX, and every engine of Nadir
reads them. An oQh model has files of its own, that only the app that made them can read.
"""

from __future__ import annotations

import re
from typing import Any

_NAME = re.compile(r"(?<![a-z0-9])oq(\d(?:\.\d)?)([eh]*)(?![a-z0-9])", re.IGNORECASE)
_KEY = "omlx_oqh"  # In the config.json of an oQh model.
CANNOT_READ = "Its format, oQh, can only be read by the app that made it. Choose an oQ or oQe version of this model."


def oq_level(name: str) -> str:
    """``oQ3.5e``, as Hugging Face writes it, or nothing for another format."""
    found = _NAME.search(name)
    return f"oQ{found[1]}{found[2].lower()}" if found else ""


def oq_bits(name: str) -> float | None:
    """The mean number of bits that the name announces."""
    found = _NAME.search(name)
    return float(found[1]) if found else None


def oqh_refusal(name: str, config: dict[str, Any]) -> str:
    """Why this model cannot run. Empty when it is not an oQh model."""
    return CANNOT_READ if _KEY in config or oq_level(name).endswith("h") else ""
