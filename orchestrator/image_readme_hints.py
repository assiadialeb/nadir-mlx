"""Parse mflux-generate flags from model READMEs (no mflux import: the dashboard needs it)."""

from __future__ import annotations

import re
from typing import Any

MFLUX_GENERATE_CMD = re.compile(
    r"mflux-generate(?:-[\w-]+)?\s+([^`\n]+)",
    re.IGNORECASE,
)


def _parse_flag_int(command: str, *flags: str) -> int | None:
    for flag in flags:
        match = re.search(rf"{re.escape(flag)}\s+(\d+)", command)
        if match:
            return int(match.group(1))
    return None


def _parse_flag_float(command: str, flag: str) -> float | None:
    match = re.search(rf"{re.escape(flag)}\s+([\d.]+)", command)
    if match:
        return float(match.group(1))
    return None


def _parse_flag_str(command: str, flag: str) -> str | None:
    match = re.search(rf"{re.escape(flag)}\s+(\S+)", command)
    if match:
        return match.group(1)
    return None


def parse_readme_inference_hints_from_text(content: str) -> dict[str, Any]:
    """Parse mflux-generate flags from README markdown text."""
    commands = MFLUX_GENERATE_CMD.findall(content)
    if not commands:
        return {}

    command = max(commands, key=len)
    hints: dict[str, Any] = {"source": "readme"}

    base_model = _parse_flag_str(command, "--base-model")
    if base_model:
        hints["flux_base_model"] = base_model

    steps = _parse_flag_int(command, "--steps")
    if steps is not None:
        hints["quality_steps"] = steps

    guidance = _parse_flag_float(command, "--guidance")
    if guidance is not None:
        hints["default_guidance"] = guidance
        hints["use_guidance"] = guidance > 0

    quantize = _parse_flag_int(command, "--quantize", "-q")
    if quantize is not None:
        hints["quantize"] = quantize

    width = _parse_flag_int(command, "--width")
    height = _parse_flag_int(command, "--height")
    if width is not None:
        hints["default_width"] = width
    if height is not None:
        hints["default_height"] = height

    return hints
