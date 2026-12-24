"""Live STT transcription matches mlx-audio's streaming API (MLX-147)."""

from __future__ import annotations

import inspect
import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from orchestrator import stt_server
from orchestrator.inference_auth import require_inference_api_key
from orchestrator.stt_streaming import (
    TranscriptionOptions,
    WHISPER_LIVE_MAX_CHUNK_SECONDS,
    build_generate_kwargs,
)

pytestmark = pytest.mark.ticket("MLX-147")


class FakeWhisper:
    """Same live signature as mlx-audio: any other option is a TypeError."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = texts
        self.options: dict[str, object] = {}

    def generate_streaming(
        self, audio, *, chunk_duration=1.0, language=None, task="transcribe", frame_threshold=25
    ):
        self.options = {"chunk_duration": chunk_duration, "language": language, "task": task}
        for index, text in enumerate(self.texts):
            yield SimpleNamespace(text=text, is_final=index == len(self.texts) - 1)


class FakeParakeet:
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def generate(self, audio, *, chunk_duration, stream):
        return iter([SimpleNamespace(text=text, is_final=False) for text in self.texts])


@pytest.fixture
def transcribe(monkeypatch: pytest.MonkeyPatch):
    """Post a file to the live route and return its (event, payload) list."""
    monkeypatch.setitem(
        stt_server.app.dependency_overrides, require_inference_api_key, lambda: None
    )
    monkeypatch.setattr(
        stt_server, "_decode_uploaded_audio", lambda data: np.zeros(1600, dtype=np.float32)
    )
    monkeypatch.setattr(stt_server, "_waveform_for_backend", lambda waveform, backend: waveform)

    def post(model: object, backend: str = "whisper", **form: str) -> list[tuple[str, dict]]:
        monkeypatch.setattr(stt_server, "_state", {"model": model, "backend": backend})
        response = TestClient(stt_server.app).post(
            "/v1/audio/transcriptions/stream", files={"file": ("a.wav", b"audio")}, data=form
        )
        assert response.status_code == 200
        frames = [frame.split("\n") for frame in response.text.strip().split("\n\n")]
        return [(name[7:], json.loads(data[6:])) for name, data in frames]

    return post


@pytest.mark.ac("MLX-147:AC1")
def test_whisper_live_transcription_works_with_every_form_field(transcribe) -> None:
    model = FakeWhisper(["Bonjour"])

    events = transcribe(
        model,
        language="fr",
        chunk_duration="2",
        prompt="Nadir",
        temperature="0.2",
        word_timestamps="true",
    )

    assert [name for name, _ in events] == ["transcript", "transcript", "done"]
    assert model.options == {"chunk_duration": 2.0, "language": "fr", "task": "transcribe"}


@pytest.mark.ac("MLX-147:AC1")
def test_live_options_are_accepted_by_the_installed_mlx_audio() -> None:
    whisper = pytest.importorskip("mlx_audio.stt.models.whisper.whisper")
    options = build_generate_kwargs(
        TranscriptionOptions(
            task="transcribe",
            language="fr",
            chunk_duration=1.0,
            word_timestamps=True,
            prompt="Nadir",
            temperature=0.2,
        ),
        stream=True,
    )

    inspect.signature(whisper.Model.generate_streaming).bind(None, "audio", **options)


@pytest.mark.ac("MLX-147:AC2")
@pytest.mark.parametrize(
    ("fake", "backend"), [(FakeWhisper, "whisper"), (FakeParakeet, "parakeet")]
)
def test_deltas_hold_new_text_and_completed_holds_everything(transcribe, fake, backend) -> None:
    events = transcribe(fake([" No", " no", "", " thanks."]), backend)

    transcripts = [payload for name, payload in events if name == "transcript"]
    assert [item["text"] for item in transcripts] == [" No", " no", " thanks.", "No no thanks."]
    assert transcripts[-1]["object"] == "stt.transcript.completed"
    assert transcripts[-1]["is_final"] is True


@pytest.mark.ac("MLX-147:AC3")
def test_whisper_chunks_stay_shorter_than_its_audio_window(transcribe) -> None:
    model = FakeWhisper(["Hello"])

    transcribe(model)

    assert model.options["chunk_duration"] == WHISPER_LIVE_MAX_CHUNK_SECONDS < 30


@pytest.mark.ac("MLX-147:AC4")
def test_failure_is_logged_but_not_sent_to_the_client(transcribe, caplog) -> None:
    class Broken:
        def generate_streaming(self, audio, **options):
            raise RuntimeError("cannot read /private/path")

    with caplog.at_level(logging.ERROR, logger="orchestrator.stt_server"):
        events = transcribe(Broken())

    assert [name for name, _ in events] == ["error"]
    assert "private" not in json.dumps(events)
    assert "cannot read /private/path" in caplog.text


@pytest.mark.ticket("MLX-206")
@pytest.mark.ac("MLX-206:AC5")
@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/v1/audio/transcriptions/stream"])
def test_the_length_of_the_recording_is_given_whatever_the_format(transcribe, monkeypatch, path) -> None:
    transcribe(FakeWhisper(["Bonjour"]))
    monkeypatch.setattr(stt_server, "_run_transcription", lambda *_values: {"text": "Bonjour", "duration": 0.1})
    answer = TestClient(stt_server.app).post(path, files={"file": ("a.wav", b"audio")}, data={"response_format": "text"})
    assert answer.headers["X-Nadir-Audio-Seconds"] == "0.100"
