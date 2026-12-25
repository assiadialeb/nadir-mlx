"""The prompt cache of the models that read images (MLX-168)."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from orchestrator import memory_pressure, mlx_vlm_launcher, server_manager
from orchestrator.prompt_cache import multimodal_prompt_cache_bytes
from orchestrator.server_config_schema import (
    parse_server_config_from_post,
    validate_and_normalize_server_config,
)

pytestmark = pytest.mark.ticket("MLX-168")

GIB = 1024**3


@pytest.fixture
def mac(monkeypatch):
    """Give the Mac a size in GiB."""
    def size(gib: int | None) -> None:
        total = gib and gib * GIB
        monkeypatch.setattr("orchestrator.prompt_cache.host_total_bytes", lambda: total)
    size(32)
    return size


@pytest.mark.ac("MLX-168:AC3")
@pytest.mark.parametrize(("gib", "limit"), [(None, 1), (4, 1), (16, 2), (32, 4), (64, 8), (256, 8)])
def test_the_limit_follows_the_size_of_the_mac(mac, gib, limit) -> None:
    mac(gib)
    assert multimodal_prompt_cache_bytes({}) == limit * GIB
    assert multimodal_prompt_cache_bytes(None) == limit * GIB


@pytest.mark.ac("MLX-168:AC3")
def test_the_limit_is_counted_before_a_model_starts(mac) -> None:
    def total(config):
        with patch.object(memory_pressure, "_estimate_weights_bytes", return_value=10 * GIB):
            return memory_pressure.estimate_instance_footprint("m", config, launch_mode="MULTIMODAL").total_bytes

    without = total({"prompt_cache": False})
    assert total({}) - without == 4 * GIB
    assert total({"advanced": {"prompt_cache_bytes": 2 * GIB}}) - without == 2 * GIB


def _command(tmp_path, config: dict) -> list[str]:
    with (
        patch.object(server_manager, "models_root_path", return_value=tmp_path),
        patch.object(server_manager, "_get_python_bin", return_value="python"),
    ):
        return server_manager._build_launch_command(str(tmp_path / "m"), 11400, "MULTIMODAL", config, "m")


@pytest.mark.ac("MLX-168:AC5")
def test_each_server_can_turn_it_off(mac, tmp_path) -> None:
    form = {"config_prompt_cache": "on"}
    kept = parse_server_config_from_post(form, "MULTIMODAL", "m")
    off = parse_server_config_from_post({}, "MULTIMODAL", "m")
    # A server saved before this choice existed.
    older = validate_and_normalize_server_config("MULTIMODAL", {"model_id": "m"}, "m")

    assert (kept["prompt_cache"], off["prompt_cache"], older["prompt_cache"]) == (True, False, True)
    command = _command(tmp_path, kept)
    assert command[command.index("--prompt-cache-bytes") + 1] == str(4 * GIB)
    assert "--prompt-cache-bytes" not in _command(tmp_path, off)
    assert "--prompt-cache-bytes" in _command(tmp_path, {"host": "127.0.0.1"})


def test_the_choice_is_only_for_the_models_that_read_images() -> None:
    assert "prompt_cache" not in parse_server_config_from_post({}, "TEXT", "m")
    config = validate_and_normalize_server_config(
        "MULTIMODAL", {"advanced": {"prompt_cache_bytes": 2 * GIB}}, "m"
    )
    assert multimodal_prompt_cache_bytes(config) == 2 * GIB
    with pytest.raises(ValueError, match="minimum"):
        validate_and_normalize_server_config("MULTIMODAL", {"advanced": {"prompt_cache_bytes": 1}}, "m")


@pytest.mark.ac("MLX-168:AC4")
@pytest.mark.ac("MLX-168:AC5")
@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        (str(2 * GIB), {
            "APC_ENABLED": "1", "APC_MEMORY_MAX_GB": "2.0",
            "APC_NUM_BLOCKS": "32768", "APC_CHECKPOINT_ENTRIES": "64", "APC_CHECKPOINT_GUARD_TOKENS": "32",
        }),
        (None, {"APC_ENABLED": "0"}),
    ],
)
def test_nothing_is_written_on_the_disk(limit, expected) -> None:
    with patch.dict(os.environ, {"APC_ENABLED": "1", "APC_DISK_ENABLED": "1"}, clear=True):
        mlx_vlm_launcher._configure_prompt_cache(limit)
        assert dict(os.environ) == {**expected, "APC_DISK_ENABLED": "0"}
