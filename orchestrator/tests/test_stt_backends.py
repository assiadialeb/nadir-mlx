"""Tests for STT backend detection and generate kwargs (MLX-140)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from django.test import SimpleTestCase, override_settings

from orchestrator.model_utils import is_stt_focused_model, supports_stt_mode
from orchestrator.stt_backends import detect_stt_backend, is_stt_backend_name
from orchestrator.stt_streaming import (
    TranscriptionOptions,
    build_generate_kwargs,
    iter_transcription_sse,
)
from orchestrator.whisper_assets import is_stt_servable


def _write_stt_folder(
    root: Path,
    *,
    name: str,
    model_type: str,
    with_weights: bool = True,
    with_preprocessor: bool = False,
) -> Path:
    model_path = root / name
    model_path.mkdir(parents=True, exist_ok=True)
    (model_path / "config.json").write_text(
        json.dumps({"model_type": model_type}),
        encoding="utf-8",
    )
    if with_weights:
        (model_path / "model.safetensors").write_bytes(b"")
    if with_preprocessor:
        (model_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    return model_path


@pytest.mark.ticket("MLX-140")
@pytest.mark.ac("MLX-140:AC1")
class SttBackendDetectionTests(SimpleTestCase):
    def test_detect_stt_backend_parakeet_from_folder_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = _write_stt_folder(
                Path(tmp),
                name="parakeet-tdt-0.6b-v3",
                model_type="",
            )
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            self.assertEqual(detect_stt_backend(model_path), "parakeet")

    def test_detect_stt_backend_parakeet_from_model_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = _write_stt_folder(
                Path(tmp),
                name="custom-asr",
                model_type="parakeet",
            )
            self.assertEqual(detect_stt_backend(model_path), "parakeet")

    def test_is_stt_backend_name_matches_parakeet_and_whisper(self) -> None:
        self.assertTrue(is_stt_backend_name("parakeet-tdt-0.6b-v3"))
        self.assertTrue(is_stt_backend_name("whisper-small-mlx"))
        self.assertFalse(is_stt_backend_name("Llama-3-8B"))

    @override_settings(MODELS_DIR="/tmp")
    @patch("orchestrator.model_utils.is_model_complete", return_value=True)
    def test_is_stt_focused_model_accepts_parakeet_folder(
        self,
        _mock_complete: object,
    ) -> None:
        self.assertTrue(is_stt_focused_model("/tmp/parakeet-tdt-0.6b-v3"))

    def test_is_stt_servable_accepts_parakeet_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = _write_stt_folder(
                Path(tmp),
                name="parakeet-tdt-0.6b-v3",
                model_type="parakeet",
            )
            self.assertTrue(is_stt_servable(model_path))
            with override_settings(MODELS_DIR=tmp):
                self.assertTrue(supports_stt_mode(model_path))


@pytest.mark.ticket("MLX-140")
@pytest.mark.ac("MLX-140:AC3")
class SttGenerateKwargsTests(SimpleTestCase):
    def test_build_generate_kwargs_whisper_keeps_legacy_fields(self) -> None:
        kwargs = build_generate_kwargs(
            TranscriptionOptions(
                task="transcribe",
                language="fr",
                chunk_duration=30.0,
                word_timestamps=True,
                prompt="hello",
                temperature=0.2,
                backend="whisper",
            ),
            stream=False,
        )
        self.assertEqual(kwargs["task"], "transcribe")
        self.assertEqual(kwargs["language"], "fr")
        self.assertEqual(kwargs["initial_prompt"], "hello")
        self.assertEqual(kwargs["temperature"], 0.2)
        self.assertTrue(kwargs["word_timestamps"])

    def test_build_generate_kwargs_parakeet_omits_whisper_only_fields(self) -> None:
        kwargs = build_generate_kwargs(
            TranscriptionOptions(
                task="transcribe",
                language="fr",
                chunk_duration=15.0,
                word_timestamps=True,
                prompt="hello",
                temperature=0.2,
                backend="parakeet",
            ),
            stream=False,
        )
        self.assertEqual(kwargs, {"chunk_duration": 15.0, "stream": False})

    def test_iter_transcription_sse_parakeet_uses_generate_stream(self) -> None:
        mock_model = MagicMock()
        del mock_model.generate_streaming
        mock_model.generate.return_value = [
            SimpleNamespace(text="Hi", is_final=False),
            SimpleNamespace(text=" there", is_final=True),
        ]
        chunks = b"".join(
            iter_transcription_sse(
                mock_model,
                np.zeros(1600, dtype=np.float32),
                TranscriptionOptions(
                    task="transcribe",
                    language=None,
                    chunk_duration=5.0,
                    word_timestamps=False,
                    prompt=None,
                    temperature=None,
                    backend="parakeet",
                ),
                payload_from_result=MagicMock(),
            ),
        )
        self.assertIn(b"Hi there", chunks)
        call_kwargs = mock_model.generate.call_args.kwargs
        self.assertEqual(call_kwargs.get("stream"), True)
        self.assertNotIn("task", call_kwargs)


@pytest.mark.ticket("MLX-140")
@pytest.mark.ac("MLX-140:AC2")
class SttParakeetBootstrapTests(SimpleTestCase):
    def test_parakeet_main_skips_whisper_asset_bootstrap(self) -> None:
        from orchestrator import stt_server

        with tempfile.TemporaryDirectory() as tmp:
            model_path = _write_stt_folder(
                Path(tmp),
                name="parakeet-tdt-0.6b-v3",
                model_type="parakeet",
            )
            args = SimpleNamespace(
                model=str(model_path),
                host="127.0.0.1",
                port=11499,
                model_id="parakeet",
                default_language=None,
                default_chunk_duration=30.0,
            )
            with (
                patch.object(stt_server, "_parse_args", return_value=args),
                patch(
                    "mlx_audio.utils.load_model",
                    create=True,
                    return_value=MagicMock(),
                ) as mock_load,
                patch(
                    "orchestrator.whisper_assets.ensure_whisper_hf_assets"
                ) as mock_bootstrap,
                patch.object(stt_server.uvicorn, "run"),
            ):
                stt_server.main()

            mock_load.assert_called_once()
            mock_bootstrap.assert_not_called()
            self.assertEqual(stt_server._state.get("backend"), "parakeet")


@pytest.mark.ticket("MLX-140")
@pytest.mark.ac("MLX-140:AC4")
class SttTranslationGuardTests(SimpleTestCase):
    def test_create_translation_rejects_parakeet_backend(self) -> None:
        from fastapi.testclient import TestClient

        from orchestrator import stt_server

        stt_server._state["model"] = MagicMock()
        stt_server._state["backend"] = "parakeet"
        stt_server._state["model_id"] = "parakeet"
        stt_server._state["created"] = 1.0
        stt_server._state["defaults"] = stt_server.TranscriptionDefaults()

        with patch(
            "orchestrator.inference_auth.require_inference_api_key",
            return_value=None,
        ):
            client = TestClient(stt_server.app)
            response = client.post(
                "/v1/audio/translations",
                files={"file": ("sample.wav", b"RIFF", "audio/wav")},
                data={"model": "parakeet"},
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Whisper", response.json().get("detail", ""))
