"""Native Mistral snapshots (params.json, no config.json) served by mlx_vlm (MLX-144)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from django.test import override_settings

from orchestrator.model_utils import (
    get_model_capabilities,
    is_model_complete,
    is_native_mistral_vision_model,
    supports_multimodal_mode,
)

pytestmark = pytest.mark.ticket("MLX-144")

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARDS = ("consolidated-00001-of-00002.safetensors", "consolidated-00002-of-00002.safetensors")
NANO_PARAMS = {
    "dim": 64,
    "n_layers": 2,
    "gdp": {"n_heads": 2},
    "hybrid_layer_pattern": ["gdp", "attention"],
    "vision_encoder": {"hidden_size": 32, "image_size": 64},
}


@pytest.fixture
def models_dir(tmp_path: Path):
    """Point MODELS_DIR at a temporary directory."""
    root = tmp_path / "models"
    root.mkdir()
    with override_settings(MODELS_DIR=str(root)):
        yield root


def _write_native_snapshot(
    models_dir: Path,
    name: str = "NemoChonk-Nano-95B-A7B-Preview",
    *,
    params: dict | None = None,
    shard_bytes: dict[str, bytes] | None = None,
) -> Path:
    """Write a minimal native Mistral snapshot: params.json, tekken.json, consolidated shards."""
    folder = models_dir / name
    folder.mkdir()
    (folder / "params.json").write_text(json.dumps(params or NANO_PARAMS), encoding="utf-8")
    (folder / "tekken.json").write_text("{}", encoding="utf-8")
    weight_map = {f"layers.{i}.weight": shard for i, shard in enumerate(SHARDS)}
    (folder / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    contents = shard_bytes if shard_bytes is not None else {shard: b"w" for shard in SHARDS}
    for shard, data in contents.items():
        (folder / shard).write_bytes(data)
    return folder


@pytest.mark.ac("MLX-144:AC1")
def test_ac1_native_snapshot_with_all_shards_is_complete(models_dir: Path) -> None:
    folder = _write_native_snapshot(models_dir)
    assert is_model_complete(folder)


@pytest.mark.ac("MLX-144:AC1")
def test_ac1_native_snapshot_with_missing_shard_is_incomplete(models_dir: Path) -> None:
    folder = _write_native_snapshot(models_dir, shard_bytes={SHARDS[0]: b"w"})
    assert not is_model_complete(folder)


@pytest.mark.ac("MLX-144:AC1")
def test_ac1_native_snapshot_with_empty_shard_is_incomplete(models_dir: Path) -> None:
    folder = _write_native_snapshot(models_dir, shard_bytes={SHARDS[0]: b"w", SHARDS[1]: b""})
    assert not is_model_complete(folder)


@pytest.mark.ac("MLX-144:AC1")
def test_ac1_params_json_without_index_is_incomplete(models_dir: Path) -> None:
    folder = _write_native_snapshot(models_dir)
    (folder / "consolidated.safetensors.index.json").unlink()
    assert not is_model_complete(folder)


@pytest.mark.ac("MLX-144:AC1")
def test_ac1_index_shard_outside_models_dir_is_incomplete(models_dir: Path) -> None:
    folder = _write_native_snapshot(models_dir)
    (models_dir.parent / "outside.safetensors").write_bytes(b"w")
    (folder / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layers.0.weight": "../../outside.safetensors"}}),
        encoding="utf-8",
    )
    assert not is_model_complete(folder)


@pytest.mark.ac("MLX-144:AC1")
def test_ac1_symlinked_shard_to_external_cache_still_counts(models_dir: Path) -> None:
    cache = models_dir.parent / "hf-cache"
    cache.mkdir()
    blob = cache / "blob"
    blob.write_bytes(b"w")
    folder = _write_native_snapshot(models_dir, shard_bytes={SHARDS[0]: b"w"})
    (folder / SHARDS[1]).symlink_to(blob)
    assert is_model_complete(folder)


@pytest.mark.ac("MLX-144:AC2")
def test_ac2_native_vision_snapshot_is_multimodal_only(models_dir: Path) -> None:
    folder = _write_native_snapshot(models_dir)

    assert is_native_mistral_vision_model(folder)
    assert supports_multimodal_mode(folder)
    caps = get_model_capabilities(folder.name)
    assert caps["supports_multimodal"] is True
    assert caps["supports_text"] is False


@pytest.mark.ac("MLX-144:AC3")
def test_ac3_native_snapshot_without_vision_encoder_is_not_multimodal(models_dir: Path) -> None:
    params = {key: value for key, value in NANO_PARAMS.items() if key != "vision_encoder"}
    folder = _write_native_snapshot(models_dir, "Mistral-Native-Text", params=params)

    assert is_model_complete(folder)
    assert not supports_multimodal_mode(folder)
    caps = get_model_capabilities(folder.name)
    assert caps["supports_multimodal"] is False
    assert caps["supports_text"] is False


@pytest.mark.ac("MLX-144:AC3")
def test_ac3_config_json_model_keeps_text_capability(models_dir: Path) -> None:
    folder = models_dir / "Mistral-Small-4bit"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "mistral"}), encoding="utf-8")
    (folder / "params.json").write_text(json.dumps(NANO_PARAMS), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"w")

    assert is_model_complete(folder)
    assert not is_native_mistral_vision_model(folder)
    assert not supports_multimodal_mode(folder)
    assert get_model_capabilities(folder.name)["supports_text"] is True


@pytest.mark.ac("MLX-144:AC3")
def test_ac3_config_json_vlm_keeps_multimodal_capability(models_dir: Path) -> None:
    folder = models_dir / "Qwen3-VL-8B-Instruct-4bit"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"w")

    assert supports_multimodal_mode(folder)


def _pins(filename: str) -> list[str]:
    lines = (REPO_ROOT / filename).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


@pytest.mark.ac("MLX-144:AC4")
def test_ac4_mlx_vlm_is_a_pypi_release_and_mflux_is_pinned() -> None:
    core = _pins("requirements.txt")
    vlm = [line for line in core if re.match(r"^mlx-vlm\b", line)]

    # 0.8.6 is the first release with the Mistral 5 architecture.
    assert vlm == ["mlx-vlm==0.8.6"]
    # mflux caps mlx and huggingface_hub: the list is installed as it is, without what mflux asks for (MLX-216).
    assert [line for line in core if line.startswith("mflux==")]
    assert "pip install --no-deps -r requirements.txt" in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")


@pytest.mark.ac("MLX-144:AC4")
def test_ac4_dashboard_code_imports_without_mflux() -> None:
    code = (
        "import sys; sys.modules['mflux'] = None; import django; django.setup(); "
        "import orchestrator.views, orchestrator.registry_builder, orchestrator.server_manager"
    )
    env = {**os.environ, "DJANGO_SETTINGS_MODULE": "mlx_orchestrator.settings"}
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
