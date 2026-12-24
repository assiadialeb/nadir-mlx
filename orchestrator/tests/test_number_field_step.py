"""Number inputs of the server form must accept their own valid values (MLX-148)."""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from orchestrator.server_config_schema import config_fields_for_ui_json

pytestmark = pytest.mark.ticket("MLX-148")

FORM_SCRIPT = Path(__file__).resolve().parents[1] / "static" / "orchestrator" / "js" / "models.js"


def _number_fields() -> dict[tuple[str, str], dict]:
    payload = json.loads(config_fields_for_ui_json())
    return {
        (mode, field["name"]): field
        for mode, fields in payload.items()
        for field in fields
        if field["widget"] == "number"
    }


def _browser_accepts(field: dict, value: float) -> bool:
    """HTML rule: value must be min + n * step, with a step of 1 when unset."""
    base = Decimal(str(field["min"] if field["min"] is not None else 0))
    step = Decimal(str(field["step"] if field["step"] is not None else 1))
    return (Decimal(str(value)) - base) % step == 0


@pytest.mark.parametrize("value", [0.25, 0.9, 1.0, 1.1, 1.25, 4.0])
def test_ac1_speaking_rate_accepts_usual_speeds(value: float) -> None:
    field = _number_fields()[("TTS", "speaking_rate")]
    assert field["step"] == 0.05
    assert _browser_accepts(field, value)


@pytest.mark.parametrize("value", [1.0, 2.5, 30.0, 120.0])
def test_ac2_segment_duration_accepts_decimals(value: float) -> None:
    field = _number_fields()[("STT", "chunk_duration")]
    assert field["step"] == 0.5
    assert _browser_accepts(field, value)


def test_ac1_ac2_form_script_applies_the_step() -> None:
    assert "input.step = field.step" in FORM_SCRIPT.read_text(encoding="utf-8")


def test_ac3_defaults_are_valid_for_the_browser() -> None:
    rejected = [
        key
        for key, field in _number_fields().items()
        if field["default"] is not None and not _browser_accepts(field, field["default"])
    ]
    assert rejected == []


def test_ac4_whole_number_fields_keep_the_browser_step() -> None:
    decimal_fields = {("TTS", "speaking_rate"), ("STT", "chunk_duration")}
    decimal_fields |= {(mode, name) for mode in ("TEXT", "MULTIMODAL") for name in ("temp", "top_p", "repetition_penalty")}
    steps = {key: field["step"] for key, field in _number_fields().items()}
    assert {key for key, step in steps.items() if step is not None} == decimal_fields
