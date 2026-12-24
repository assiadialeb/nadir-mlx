"""Launch commands and redirect filters after the quality pass (MLX-155)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from orchestrator import server_manager
from orchestrator.security_utils import build_models_redirect_url

pytestmark = [pytest.mark.ticket("MLX-155"), pytest.mark.ac("MLX-155:AC2")]


@pytest.mark.parametrize(
    ("mode", "launcher", "extra"),
    [
        ("TEXT", "mlx_launcher", []),
        ("MULTIMODAL", "mlx_vlm_launcher", ["--max-tokens", "2048"]),
        ("EMBEDDING", "mlx_embedding_launcher", []),
        ("RERANKER", "mlx_reranker_launcher", ["--disable-batching"]),
        ("IMAGE", "mlx_image_launcher", []),
        ("TTS", "mlx_tts_launcher", ["--default-voice", "af"]),
        ("STT", "mlx_stt_launcher", ["--default-language", "fr"]),
    ],
)
def test_each_mode_starts_its_own_launcher(tmp_path, mode, launcher, extra) -> None:
    config = {"disable_batching": True, "voice_id": "af", "language": "fr", "prompt_cache": False}
    model = tmp_path / "demo"
    with (
        patch.object(server_manager, "models_root_path", return_value=tmp_path),
        patch.object(server_manager, "_get_python_bin", return_value="python"),
    ):
        command = server_manager._build_launch_command(str(model), 11400, mode, config, "demo")

    assert command[:5] == ["python", "-m", f"orchestrator.{launcher}", "--model", str(model)]
    assert command[command.index("--model-id") + 1] == "demo"
    if mode != "TEXT":
        assert command[command.index("--model-id") + 2 :] == extra


@pytest.mark.parametrize(
    ("params", "kept"),
    [
        ({"tab": "hub"}, "tab=hub"),
        ({"tab": "other"}, None),
        ({"fits_mac": "1"}, "fits_mac=1"),
        ({"fits_mac": "yes"}, None),
        ({"q": "   "}, None),
        ({"q": "qwen"}, "q=qwen"),
    ],
)
def test_redirect_keeps_only_known_values(params, kept) -> None:
    url = build_models_redirect_url(params)
    assert (kept in url) if kept else ("=" not in url)
