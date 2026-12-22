"""Tests for scripts/build_model_registry.py (the network part is replaced)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest

from orchestrator.model_registry import REGISTRY_PATH

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_model_registry.py"
BUILD = "orchestrator.registry_builder.build_registry_file"

pytestmark = [pytest.mark.ticket("MLX-155"), pytest.mark.ac("MLX-155:AC4")]


@pytest.fixture
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_model_registry", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dry_run_builds_without_writing(script, monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", [SCRIPT.name, "--dry-run", "--limit", "3"])
    with patch(BUILD, return_value={"models": {"a": {}, "b": {}}}) as build:
        assert script.main() == 0

    options = build.call_args.kwargs
    assert options["dry_run"] is True
    assert options["limit"] == 3
    assert options["output_path"] == REGISTRY_PATH
    assert f"Would write 2 model entries to {REGISTRY_PATH}" in capsys.readouterr().out


def test_limit_below_one_is_refused(script, monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", [SCRIPT.name, "--limit", "0"])
    with patch(BUILD) as build:
        assert script.main() == 1

    build.assert_not_called()
    assert "--limit must be >= 1" in capsys.readouterr().err
