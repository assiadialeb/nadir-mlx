"""The check that stops the build of a Mac app with a wrong package (MLX-156)."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest

from mlx_orchestrator.paths import CODE_DIR

pytestmark = [pytest.mark.ticket("MLX-156"), pytest.mark.ac("MLX-156:AC1")]


@pytest.fixture
def check():
    spec = importlib.util.spec_from_file_location(
        "check_runtime", CODE_DIR / "desktop" / "scripts" / "check-runtime.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _package(name: str, *tags: str) -> SimpleNamespace:
    wheel = "Wheel-Version: 1.0\n" + "".join(f"Tag: {tag}\n" for tag in tags)
    return SimpleNamespace(metadata={"Name": name}, read_text=lambda _file: wheel)


def test_a_package_for_a_later_macos_is_found(check) -> None:
    packages = [
        _package("pure", "py3-none-any"),
        _package("old", "cp312-cp312-macosx_11_0_arm64"),
        _package("both", "cp312-cp312-macosx_11_0_arm64", "cp312-cp312-macosx_26_0_arm64"),
        _package("new", "cp312-cp312-macosx_27_0_arm64"),
    ]
    assert check.too_recent(packages, 15) == ["new: made for macOS 27"]


def test_a_package_that_does_not_load_stops_the_build(check, monkeypatch, capsys) -> None:
    monkeypatch.setattr(check, "distributions", list)
    monkeypatch.setattr(check, "MODULES", ("json",))
    check.main(15)
    assert "1 packages load" in capsys.readouterr().out

    monkeypatch.setattr(check, "MODULES", ("json", "no_such_package"))
    with pytest.raises(SystemExit, match="no_such_package: ModuleNotFoundError"):
        check.main(15)
