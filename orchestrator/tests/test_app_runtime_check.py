"""The check that stops the build of a Mac app with a wrong package (MLX-156)."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from importlib.metadata import requires
from types import SimpleNamespace

import pytest

from mlx_orchestrator.paths import CODE_DIR
from orchestrator.vendor.lm_eval_runner import INDUSTRY_LITE_DEPENDENCIES, INDUSTRY_LITE_TASKS

pytestmark = [pytest.mark.ticket("MLX-156"), pytest.mark.ac("MLX-156:AC1")]


@pytest.fixture
def check():
    spec = importlib.util.spec_from_file_location(
        "check_runtime", CODE_DIR / "desktop" / "scripts" / "check-runtime.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pinned(file: str) -> set[str]:
    lines = (CODE_DIR / file).read_text().splitlines()
    return {_plain(line.split("==")[0]) for line in lines if "==" in line}


def _plain(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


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


@pytest.mark.ticket("MLX-180")
@pytest.mark.ac("MLX-180:AC2")
def test_a_missing_quality_test_stops_the_build(check, monkeypatch) -> None:
    assert set(check.QUALITY_TESTS) == set(INDUSTRY_LITE_TASKS.split(","))
    assert set(INDUSTRY_LITE_DEPENDENCIES) < set(check.MODULES)
    monkeypatch.setattr(check, "distributions", list)
    monkeypatch.setattr(check, "MODULES", ("json",))
    monkeypatch.setattr(check, "QUALITY_TESTS", ("gsm8k", "no_such_test"))
    with pytest.raises(SystemExit, match="lm_eval: no test named no_such_test$"):
        check.main(15)


@pytest.mark.ticket("MLX-180")
@pytest.mark.ac("MLX-180:AC1")
def test_the_packages_of_the_quality_tests_are_pinned() -> None:
    pinned = _pinned("requirements.txt") | _pinned("no-deps/requirements.txt")
    assert {"lm-eval", "nltk", *INDUSTRY_LITE_DEPENDENCIES} <= pinned
    assert not (CODE_DIR / "requirements-quality.txt").exists()


@pytest.mark.ticket("MLX-216")
@pytest.mark.ac("MLX-216:AC1")
def test_the_package_with_a_known_flaw_is_not_installed() -> None:
    """sqlitedict (CVE-2024-35515): lm-eval asks for it, so lm-eval must stay out of the file that installs what is asked."""
    everything = _pinned("requirements.txt")
    assert _pinned("no-deps/requirements.txt") == {"lm-eval"} and "lm-eval" not in everything
    assert "sqlitedict" not in everything | _pinned("requirements-image.txt")
    script = (CODE_DIR / "desktop/scripts/build-runtime.sh").read_text()
    assert '--no-deps -r "$checkout/no-deps/requirements.txt"' in script


@pytest.mark.ticket("MLX-216")
@pytest.mark.ac("MLX-216:AC1")
def test_nothing_else_that_lm_eval_asks_for_is_missing() -> None:
    """Nothing installs it for us any more: a new version can ask for a new package."""
    asked = {_plain(re.match(r"[\w.-]+", line)[0]) for line in requires("lm-eval") if "extra ==" not in line}
    assert asked - _pinned("requirements.txt") == {"sqlitedict"}


@pytest.mark.ticket("MLX-216")
@pytest.mark.ac("MLX-216:AC1")
def test_lm_eval_works_without_it() -> None:
    code = "import sys; sys.modules['sqlitedict'] = None; import lm_eval.__main__, lm_eval.evaluator, lm_eval.models.openai_completions"
    done = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
