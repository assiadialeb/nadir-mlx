"""Pytest hooks for CI (ubuntu-latest) where MLX runtime is not available."""

from __future__ import annotations

import importlib.machinery
import os
import sys
from collections import deque
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from orchestrator import budgets
from orchestrator.batch_file_store import batch_files_dir
from orchestrator.gateway_telemetry_services import flush_gateway_timing_writes

pytest_plugins = ("orchestrator.tests.plugins.vela_rp_marks", "orchestrator.tests.company")

# reportportal-client posts usage data to Google Analytics unless this is set.
os.environ["AGENT_NO_ANALYTICS"] = "1"

MLX_CORE_MODULE = "mlx.core"
MLX_AUDIO_STT_UTILS_MODULE = "mlx_audio.stt.utils"
MLX_AUDIO_IO_MODULE = "mlx_audio.audio_io"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _make_stub_module(name: str, *, is_package: bool = False) -> ModuleType:
    existing = sys.modules.get(name)
    if existing is not None and getattr(existing, "__spec__", None) is not None:
        return existing

    module = ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    if is_package:
        module.__path__ = []  # type: ignore[attr-defined]
    sys.modules[name] = module
    return module


def _stub_mlx_runtime() -> None:
    """Stub MLX imports for test collection without pulling CUDA wheels on Linux CI."""
    if not _env_flag("NADIR_CI_STUB_MLX"):
        return

    mlx = _make_stub_module("mlx", is_package=True)
    mlx_core = MagicMock(name=MLX_CORE_MODULE)
    mlx_core.__spec__ = importlib.machinery.ModuleSpec(MLX_CORE_MODULE, loader=None)
    mlx_core.array = MagicMock(name="mlx.array")
    sys.modules[MLX_CORE_MODULE] = mlx_core
    mlx.core = mlx_core

    for package_name in (
        "mlx.nn",
        "mlx_lm",
        "mlx_lm.server",
        "mlx_lm.utils",
        "mlx_lm.models",
        "mlx_lm.models.cache",
        "mlx_vlm",
        "mlx_vlm.utils",
        "mlx_vlm.server.cli",
        "mlx_audio",
        "mlx_audio.utils",
        MLX_AUDIO_STT_UTILS_MODULE,
        "mlx_embeddings",
        "mlx_embeddings.utils",
    ):
        _make_stub_module(package_name, is_package=True)

    # What the ranking server takes from mlx-lm.
    for module_name, names in {
        "mlx_lm.utils": ("load_model", "load_tokenizer"),
        "mlx_lm.models.cache": ("make_prompt_cache", "trim_prompt_cache"),
    }.items():
        for name in names:
            setattr(sys.modules[module_name], name, MagicMock(name=f"{module_name}.{name}"))

    mlx_audio_io = MagicMock(name=MLX_AUDIO_IO_MODULE)
    mlx_audio_io.__spec__ = importlib.machinery.ModuleSpec(MLX_AUDIO_IO_MODULE, loader=None)
    mlx_audio_io.write = MagicMock(name=f"{MLX_AUDIO_IO_MODULE}.write")
    mlx_audio_io.read = MagicMock(name=f"{MLX_AUDIO_IO_MODULE}.read")
    sys.modules[MLX_AUDIO_IO_MODULE] = mlx_audio_io

    mlx_stt_utils = MagicMock(name=MLX_AUDIO_STT_UTILS_MODULE)
    mlx_stt_utils.__spec__ = importlib.machinery.ModuleSpec(
        MLX_AUDIO_STT_UTILS_MODULE, loader=None
    )
    mlx_stt_utils.SAMPLE_RATE = 16_000
    mlx_stt_utils.resample_audio = MagicMock(
        name=f"{MLX_AUDIO_STT_UTILS_MODULE}.resample_audio"
    )
    sys.modules[MLX_AUDIO_STT_UTILS_MODULE] = mlx_stt_utils


_stub_mlx_runtime()


@pytest.fixture(scope="session")
def _static_folder(tmp_path_factory) -> Path:
    """Nadir makes it when it starts. Without it, each page warns (MLX-265)."""
    return tmp_path_factory.mktemp("staticfiles")


@pytest.fixture(autouse=True)
def _isolate_runtime_dirs(tmp_path, _static_folder):
    """Keep test logs, lock files and route generation out of the repo checkout."""
    from django.conf import settings
    from django.test import override_settings

    overrides = {"NADIR_RUNTIME_STATE_DIR": tmp_path / "runtime", "STATIC_ROOT": _static_folder}
    if Path(settings.NADIR_HOME) == Path(settings.BASE_DIR):
        overrides["NADIR_HOME"] = tmp_path / "nadir-home"
    # Respect class-level LOGS_DIR overrides; only redirect the default repo path.
    if Path(settings.LOGS_DIR) == Path(settings.BASE_DIR) / "logs":
        overrides["LOGS_DIR"] = tmp_path / "logs"
    with override_settings(**overrides):
        yield


@pytest.fixture(autouse=True)
def _isolate_user_settings(tmp_path, monkeypatch):
    """Never read or write the settings, or the models folder, of the developer."""
    monkeypatch.setenv("NADIR_SETTINGS_FILE", str(tmp_path / "settings.json"))
    monkeypatch.delenv("NADIR_MODELS_DIR", raising=False)
    monkeypatch.setattr("orchestrator.models_folder.NEW_INSTALL_FOLDER", tmp_path / "home" / "Nadir" / "Models")


@pytest.fixture(autouse=True)
def _isolate_gateway_env_from_dotenv(monkeypatch):
    """Keep developer .env gateway values from overriding @override_settings."""
    for key in (
        "NADIR_GATEWAY_HOST",
        "NADIR_GATEWAY_PORT",
        "NADIR_GATEWAY_PUBLIC_BASE_URL",
        "NADIR_GATEWAY_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def batch_files_tmp(tmp_path, monkeypatch):
    """Isolated on-disk batch blob dir for batch_services and gateway route tests."""
    monkeypatch.setenv("NADIR_BATCH_FILES_DIR", str(tmp_path / "batch_files"))
    batch_files_dir().mkdir(parents=True, exist_ok=True)
    return tmp_path


@pytest.fixture
def no_mlx_lm_option_probe(monkeypatch):
    """For tests that replace ``Popen``: the probe would run ``--help`` through it."""
    monkeypatch.setattr(
        "orchestrator.mlx_lm_capabilities.mlx_lm_server_cli_flags",
        frozenset,
    )


@pytest.fixture(autouse=True)
def _unknown_gpu_limit(monkeypatch) -> None:
    """The tests give the same result on every Mac, whatever its memory (MLX-171)."""
    monkeypatch.setattr("orchestrator.gpu_memory.limit_setting_mb", lambda: None)


@pytest.fixture(autouse=True)
def usage_lines(monkeypatch) -> deque[Any]:
    """The lines of usage stay here: no thread writes them while a test runs (MLX-206)."""
    waiting: deque[Any] = deque()
    monkeypatch.setattr("orchestrator.usage._start_writer", lambda: None)
    monkeypatch.setattr("orchestrator.usage._register.waiting", waiting)
    return waiting


@pytest.fixture(autouse=True)
def _late_writes_end_with_the_request(monkeypatch) -> None:
    """Two threads cannot write in the database of the tests: a request waits for what it writes after its answer."""
    send = TestClient.send

    def _send(client: TestClient, *args: Any, **options: Any) -> httpx.Response:
        try:
            return send(client, *args, **options)
        finally:
            flush_gateway_timing_writes()

    monkeypatch.setattr(TestClient, "send", _send)


@pytest.fixture(autouse=True)
def _budgets_of_this_test(monkeypatch) -> None:
    """The gateway remembers the prices and the budgets for one second: not from a test to the next (MLX-207)."""
    monkeypatch.setattr("orchestrator.budgets._desk", budgets._Desk())


@pytest.fixture(autouse=True)
def _no_people(monkeypatch) -> None:
    """Without a key, the gateway asks the database if there are people. Most of its tests have no database (MLX-205)."""
    monkeypatch.setattr("orchestrator.gateway.auth.people_exist", lambda: False)
