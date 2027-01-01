"""The memory that macOS really lets the models use (MLX-171)."""

from __future__ import annotations

import logging
import subprocess
import sys
from collections.abc import Iterator

import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse

from orchestrator import gpu_memory, mac_model_fit
from orchestrator.instance_eviction import ensure_headroom_for_load
from orchestrator.mac_model_fit import MacHardwareProfile, classify_mac_fit
from orchestrator.mcp import measures, services
from orchestrator.model_rows import LAUNCH_MODE_CAPABILITY_KEYS, build_rows
from orchestrator.models import InferenceInstance
from orchestrator.playground_tools import _memory_problem

pytestmark = [pytest.mark.ticket("MLX-171"), pytest.mark.django_db]

GB = 1024**3
_read_setting = gpu_memory.limit_setting_mb  # Before the tests replace it.


class Mac:
    """The two commands that Nadir runs to know the limit."""

    def __init__(self) -> None:
        self.setting = "0\n"
        self.limit = f"{240 * GB}\n"
        self.reads = 0

    def answer(self, command, **_options) -> str:
        if command == ["sysctl", "-n", "iogpu.wired_limit_mb"]:
            return self.setting
        if command[0] == sys.executable:
            self.reads += 1
            if self.limit:
                return self.limit
        raise subprocess.CalledProcessError(1, command)


@pytest.fixture
def mac(monkeypatch) -> Iterator[Mac]:
    fake = Mac()
    monkeypatch.setattr(gpu_memory, "limit_setting_mb", _read_setting)
    monkeypatch.setattr(gpu_memory.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(gpu_memory.subprocess, "check_output", fake.answer)
    monkeypatch.setattr(gpu_memory, "_limits", {})
    yield fake
    # Without this, the next tests would see the memory of this false Mac.
    mac_model_fit.clear_mac_hardware_profile_cache()


@pytest.fixture
def sizes(monkeypatch) -> dict[str, int]:
    """What each model needs, in GB."""
    needs = {"big": 150, "other": 100, "small": 5}
    monkeypatch.setattr(
        gpu_memory, "estimate_instance_footprint_bytes", lambda name, _config, launch_mode: needs[name] * GB
    )
    return needs


def _server(name: str, port: int, status: str = "STOPPED") -> InferenceInstance:
    return InferenceInstance.objects.create(
        model_name=name, port=port, status=status, launch_mode="TEXT", server_config={}
    )


def _model(name: str) -> dict:
    return {
        "name": name, "disk_size_bytes": GB, "disk_size_label": "1.0 GB",
        "has_launch_mode": True, LAUNCH_MODE_CAPABILITY_KEYS["TEXT"]: True,
    }


def _profile(limit: int | None) -> MacHardwareProfile:
    return MacHardwareProfile(256 * GB, "Apple M5 Ultra", "high", True, limit)


@pytest.mark.ac("MLX-171:AC1")
def test_the_fit_uses_the_real_limit(mac, monkeypatch) -> None:
    monkeypatch.setattr(mac_model_fit, "host_total_bytes", lambda: 256 * GB)
    monkeypatch.setattr(mac_model_fit, "_darwin_cpu_brand", lambda: "Apple M5 Ultra")
    profile = mac_model_fit.load_mac_hardware_profile(force_refresh=True)
    mac_model_fit.clear_mac_hardware_profile_cache()
    assert profile.gpu_limit_bytes == 240 * GB
    assert classify_mac_fit(200 * GB, profile).tier == "tight"
    assert classify_mac_fit(180 * GB, _profile(176 * GB)).tier == "too_large"
    assert classify_mac_fit(120 * GB, _profile(100 * GB)).tier == "too_large"


@pytest.mark.ac("MLX-171:AC2")
def test_without_the_limit_the_fit_uses_a_share_of_the_memory(mac) -> None:
    mac.limit = ""
    assert gpu_memory.gpu_limit_bytes() is None
    assert classify_mac_fit(190 * GB, _profile(None)).tier == "tight"
    assert classify_mac_fit(200 * GB, _profile(None)).tier == "too_large"


@pytest.mark.ac("MLX-171:AC2")
def test_nothing_is_read_or_said_outside_a_mac(mac, sizes, monkeypatch) -> None:
    monkeypatch.setattr(gpu_memory.platform, "system", lambda: "Linux")
    assert gpu_memory.gpu_limit_bytes() is None
    assert gpu_memory.gpu_room_bytes() is None
    assert gpu_memory.instance_start_warning(_server("big", 11401)) == ""
    assert "memory_warning" not in build_rows([_model("big")], [])["off"][0]
    assert mac.reads == 0


@pytest.mark.ac("MLX-171:AC3")
def test_a_model_larger_than_the_limit_is_announced(mac, sizes) -> None:
    sizes["big"] = 250
    rows = build_rows([_model("big"), _model("small")], [])["off"]
    assert rows[0]["memory_warning"] == (
        "It needs about 250 GB. Models can use 240 GB at most on this Mac. It may not start, or stop during an answer."
    )
    assert rows[1]["memory_warning"] == ""


@pytest.mark.ac("MLX-171:AC3")
def test_the_page_asks_before_the_start(client, mac, sizes, monkeypatch) -> None:
    sizes["big"] = 250
    _server("big", 11401)
    _server("small", 11402)
    monkeypatch.setattr("orchestrator.views.list_installed_models", lambda: [_model("big"), _model("small")])
    monkeypatch.setattr("orchestrator.views.refresh_instance_health", lambda instance: None)
    client.force_login(get_user_model().objects.create_user("memory-user", is_staff=True))
    page = client.get(reverse("servers")).content.decode()
    assert page.count('data-memory-name="big"') == 2  # The switch and the options.
    assert 'data-memory-name="small"' not in page
    assert 'id="memory-sheet"' in page
    assert "Start Anyway" in page


@pytest.mark.ac("MLX-171:AC4")
def test_the_models_already_running_count(mac, sizes) -> None:
    pending = _server("big", 11401)
    assert gpu_memory.instance_start_warning(pending) == ""
    running = _server("other", 11402, "RUNNING")
    assert "those already running need about 100 GB" in gpu_memory.instance_start_warning(pending)
    rows = build_rows([_model("big"), _model("other")], [pending, running])
    by_name = {row["name"]: row for row in [*rows["available"], *rows["off"]]}
    assert "already running" in by_name["big"]["memory_warning"]
    assert "memory_warning" not in by_name["other"]


@pytest.mark.ac("MLX-171:AC4")
def test_a_model_that_restarts_is_not_counted_twice(mac, sizes) -> None:
    running = _server("big", 11401, "RUNNING")
    assert gpu_memory.instance_start_warning(running) == ""
    assert gpu_memory.gpu_room_bytes() == 90 * GB
    assert gpu_memory.gpu_room_bytes(except_id=running.pk) == 240 * GB


@pytest.mark.ac("MLX-171:AC3")
def test_the_tools_of_a_model_know_the_limit(mac, sizes, monkeypatch) -> None:
    monkeypatch.setattr("orchestrator.playground_tools.host_available_bytes", lambda: 250 * GB)
    monkeypatch.setattr("orchestrator.playground_tools._footprint", lambda target: sizes[target.model_name] * GB)
    pending = _server("big", 11401)
    assert _memory_problem(pending) is None
    _server("other", 11402, "RUNNING")
    assert "140 GB can still be used" in _memory_problem(pending)
    assert measures.memory_state()["limit_for_all_models"] == 240


@pytest.mark.ac("MLX-171:AC3")
def test_the_answer_of_a_start_by_a_tool_says_it(mac, sizes, monkeypatch) -> None:
    sizes["big"] = 250
    monkeypatch.setattr(services, "restart_instance", lambda instance: instance)
    assert "It needs about 250 GB" in services.start_instance_sync(_server("big", 11401).pk)["message"]
    assert services.start_instance_sync(_server("small", 11402).pk)["message"] == "Instance started on port 11402."


@pytest.mark.ac("MLX-171:AC3")
def test_a_start_without_anybody_is_written_in_the_log(mac, sizes, monkeypatch, caplog) -> None:
    sizes["big"] = 250
    monkeypatch.setenv("NADIR_LRU_EVICTION_ENABLED", "0")
    with caplog.at_level(logging.WARNING, logger="orchestrator.instance_eviction"):
        assert ensure_headroom_for_load(_server("big", 11401)) == 0
    assert "It needs about 250 GB" in caplog.text


@pytest.mark.ac("MLX-171:AC5")
def test_the_settings_page_tells_who_chose_the_limit(client, mac) -> None:
    client.force_login(get_user_model().objects.create_user("memory-user", is_staff=True))
    page = client.get(reverse("settings")).content.decode()
    assert "240 GB at most" in page
    assert "iogpu.wired_limit_mb" not in page
    mac.setting, mac.limit = "180000\n", f"{180000 * 1024**2}\n"
    page = client.get(reverse("settings")).content.decode()
    assert "176 GB at most" in page
    assert "<code>iogpu.wired_limit_mb</code> is 180000" in page


@pytest.mark.ac("MLX-171:AC6")
def test_the_limit_is_read_once_for_each_setting(mac) -> None:
    for _page in range(3):
        assert gpu_memory.gpu_limit_bytes() == 240 * GB
    assert mac.reads == 1
    mac.setting, mac.limit = "180000", f"{176 * GB}"
    assert gpu_memory.gpu_limit_bytes() == 176 * GB
    assert mac.reads == 2


@pytest.mark.ac("MLX-171:AC6")
def test_a_failed_reading_is_tried_again_later(mac, monkeypatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(gpu_memory.time, "monotonic", lambda: now[0])
    mac.limit = ""
    assert gpu_memory.gpu_limit_bytes() is None
    assert gpu_memory.gpu_limit_bytes() is None
    assert mac.reads == 1
    now[0] += 301
    mac.limit = f"{240 * GB}"
    assert gpu_memory.gpu_limit_bytes() == 240 * GB
