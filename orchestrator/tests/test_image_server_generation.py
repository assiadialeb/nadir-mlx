"""IMAGE server generation with current mflux and MLX (MLX-146)."""

from __future__ import annotations

import base64
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from orchestrator import image_server
from orchestrator.image_progress import ImageProgressLogger
from orchestrator.inference_auth import require_inference_api_key

pytestmark = pytest.mark.ticket("MLX-146")


@pytest.fixture
def threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, list[int]]:
    """Start the server's main() with fake model code that records its threads."""
    seen: dict[str, list[int]] = {"load": [], "generate": []}
    profile = SimpleNamespace(
        family="flux1",
        config_attr="dev",
        default_guidance=4.0,
        as_api_dict=dict,
        resolve_steps=lambda quality, steps: steps or 12,
    )

    def load(model_path, profile, _loras):
        seen["load"].append(threading.get_ident())
        return object()

    def generate(model, profile, request):
        seen["generate"].append(threading.get_ident())
        return b"png"

    monkeypatch.setattr(image_server, "_state", {})
    monkeypatch.setattr(image_server, "resolve_image_profile", lambda path: profile)
    monkeypatch.setattr(image_server, "apply_quantize_override", lambda profile, bits: profile)
    monkeypatch.setattr(image_server, "_get_profile", lambda: profile)
    monkeypatch.setattr(image_server, "_parse_size", lambda size, profile: (512, 512))
    monkeypatch.setattr(image_server, "load_image_model", load)
    monkeypatch.setattr(image_server, "generate_image_bytes", generate)
    monkeypatch.setattr(image_server.uvicorn, "run", lambda *args, **kwargs: None)
    monkeypatch.setitem(
        image_server.app.dependency_overrides, require_inference_api_key, lambda: None
    )
    monkeypatch.setattr(sys, "argv", ["image_server", "--model", str(tmp_path)])
    image_server.main()
    return seen


def _generate(**body):
    return TestClient(image_server.app).post(
        "/v1/images/generations", json={"prompt": "a fox", **body}
    )


@pytest.mark.ac("MLX-146:AC1")
def test_progress_logger_accepts_arguments_added_by_mflux(capsys) -> None:
    progress = ImageProgressLogger()
    config = MagicMock(num_inference_steps=4)
    common = {"seed": 1, "prompt": "a fox", "latents": MagicMock(), "config": config}

    progress.call_before_loop(**common, control_images=None)
    progress.call_in_loop(t=0, **common, time_steps=None, added_later=None)

    assert "step 1/4" in capsys.readouterr().out


@pytest.mark.ac("MLX-146:AC2")
def test_model_is_loaded_and_used_in_the_same_thread(threads) -> None:
    response = _generate(n=2)
    assert _generate().status_code == 200

    assert response.status_code == 200
    assert [base64.b64decode(item["b64_json"]) for item in response.json()["data"]] == [b"png"] * 2
    assert len(threads["generate"]) == 3
    assert set(threads["generate"]) == set(threads["load"])
    assert threading.get_ident() not in threads["load"]


@pytest.mark.ac("MLX-146:AC3")
def test_failure_is_logged_but_not_sent_to_the_client(threads, monkeypatch, caplog) -> None:
    def fail(*args, **kwargs):
        raise RuntimeError("no Stream in /private/path")

    monkeypatch.setattr(image_server, "generate_image_bytes", fail)
    with caplog.at_level(logging.ERROR, logger="orchestrator.image_server"):
        response = _generate()

    assert response.status_code == 500
    assert "Image generation failed" in response.text
    assert "private" not in response.text
    assert "no Stream in /private/path" in caplog.text
