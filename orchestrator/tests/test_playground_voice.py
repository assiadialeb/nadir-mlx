"""The Playground speaks and transcribes (MLX-177)."""

from __future__ import annotations

import base64
import io
import json
import logging
import wave
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from django.contrib.auth import get_user_model

from orchestrator import playground_voice, playground_work, stt_server
from orchestrator.stt_streaming import TranscriptionOptions
from orchestrator.tests.test_playground import make_model, one_answer, send

pytestmark = [pytest.mark.ticket("MLX-177"), pytest.mark.django_db]

KEY = "key-of-the-apps"
SCRIPT = Path(__file__).resolve().parents[1] / "static/orchestrator/js/playground.js"


def wav(seconds: float) -> bytes:
    file = io.BytesIO()
    with wave.open(file, "wb") as sound:
        sound.setnchannels(1)
        sound.setsampwidth(2)
        sound.setframerate(8000)
        sound.writeframes(b"\0\0" * int(8000 * seconds))
    return file.getvalue()


SOUND = wav(1.5)
FILE = "data:audio/wav;base64," + base64.b64encode(SOUND).decode()
SPOKEN = httpx.Response(200, content=SOUND, headers={"content-type": "audio/wav"})
WRITTEN = httpx.Response(200, json={"text": " Bonjour. ", "duration": 3.21, "language": "fr"})


@pytest.fixture
def page(client, monkeypatch):
    monkeypatch.setattr(playground_work, "_BEAT_SECONDS", 0.01)
    client.force_login(get_user_model().objects.create_user("singer"))
    return client


@pytest.fixture
def voice(db):
    return make_model("kokoro", mode="TTS")


@pytest.fixture
def ear(db):
    return make_model("whisper", mode="STT", port=11401)


@pytest.mark.ac("MLX-177:AC1")
def test_voices_and_transcribers_are_in_the_menu(page, voice, ear) -> None:
    make_model("sleeps", mode="STT", status="STOPPED", port=11402, lifecycle="on_demand")
    menu = page.get("/playground/").content.decode().split('<select id="chat-model"')[1].split("</select>")[0]
    positions = [menu.index(text) for text in ('label="Voice"', "kokoro", 'label="Transcription"', "sleeps (asleep)", "whisper")]
    assert positions == sorted(positions)


@pytest.mark.ac("MLX-177:AC2")
@pytest.mark.ac("MLX-177:AC6")
def test_a_text_becomes_a_sound(page, voice) -> None:
    with one_answer(SPOKEN) as asked:
        _status, events = send(page, voice, text=" Bonjour ", voice="ff_siwis", speed=1.2)
        send(page, voice, text="Bonjour", voice="", speed=None)
    chosen, default = (json.loads(request.content) for request in asked)
    assert asked[0].url.path == "/v1/audio/speech"
    assert chosen == {
        "model": "kokoro-alias", "input": "Bonjour", "response_format": "wav",
        "voice": "ff_siwis", "lang_code": "f", "speed": 1.2,
    }
    assert set(default) == {"model", "input", "response_format"}
    assert events[0]["sound"] == FILE
    assert events[0]["done"]["sound_seconds"] == 1.5
    assert events[0]["done"]["seconds"] >= 0


@pytest.mark.ac("MLX-177:AC2")
def test_the_voices_are_grouped_by_language(page, voice) -> None:
    html = page.get("/playground/").content.decode()
    assert '<optgroup label="French"><option value="ff_siwis">Siwis (woman)</option></optgroup>' in html
    assert '<option value="bm_george">George (man)</option>' in html


@pytest.mark.ac("MLX-177:AC4")
@pytest.mark.ac("MLX-177:AC5")
def test_a_sound_becomes_a_text(page, ear) -> None:
    with one_answer(WRITTEN) as asked:
        _status, events = send(page, ear, sound=FILE, language="fr")
        send(page, ear, sound=FILE, language="")
    assert asked[0].url.path == "/v1/audio/transcriptions"
    assert SOUND in asked[0].content
    assert b'name="language"\r\n\r\nfr\r\n' in asked[0].content
    assert b'name="model"\r\n\r\nwhisper-alias\r\n' in asked[0].content
    assert b'name="language"' not in asked[1].content
    assert events[0]["transcript"] == "Bonjour."
    assert events[0]["done"]["sound_seconds"] == 3.2


@pytest.mark.ac("MLX-177:AC6")
@pytest.mark.parametrize("backend", ["whisper", "parakeet"])
def test_the_length_is_that_of_the_whole_file(monkeypatch, backend) -> None:
    """Parakeet gives no segments, and those of Whisper stop at the last word."""
    monkeypatch.setattr(stt_server, "_waveform_for_backend", lambda waveform, _backend: waveform)
    model = SimpleNamespace(generate=lambda _sound, **_options: SimpleNamespace(
        text="Bonjour.", segments=[{"start": 0.0, "end": 1.0}] if backend == "whisper" else None
    ))
    options = TranscriptionOptions(
        task="transcribe", language=None, chunk_duration=30.0, word_timestamps=False,
        prompt=None, temperature=None, backend=backend,
    )
    result = stt_server._run_transcription(model, np.zeros(40_000, dtype=np.float32), options)
    assert result["duration"] == 2.5


def test_an_unknown_length_is_left_out(page, ear) -> None:
    with one_answer(httpx.Response(200, json={"text": "", "duration": 0})):
        _status, events = send(page, ear, sound=FILE)
    assert events[0]["transcript"] == ""
    assert set(events[0]["done"]) == {"seconds"}


@pytest.mark.ac("MLX-177:AC3")
@pytest.mark.ac("MLX-177:AC5")
def test_the_sound_can_be_saved_and_the_text_copied() -> None:
    """The Mac app offers to save every link of this kind; the copy button is that of every page."""
    script = SCRIPT.read_text()
    assert "'Save Sound', 'nadir-sound.wav'" in script
    assert "copy.dataset.copy = event.transcript" in script


@pytest.mark.parametrize(("question", "reason"), [
    ({"text": " "}, "Write a text"),
    ({"text": "x" * 5001}, "too long"),
    ({"text": "x", "voice": "nobody"}, "unexpected"),
    ({"text": "x", "speed": 9}, "speed must be a number from 0.25 to 4"),
])
def test_a_wrong_text_is_refused_before_the_model(page, voice, question, reason) -> None:
    with one_answer(SPOKEN) as asked:
        status, events = send(page, voice, **question)
    assert (status, asked) == (400, [])
    assert reason in events[0]["error"]


@pytest.mark.parametrize(("question", "reason"), [
    ({}, "unexpected"),
    ({"sound": "https://example.com/a.wav"}, "unexpected"),
    ({"sound": "data:audio/wav;base64,é"}, "unexpected"),
    ({"sound": "data:audio/wav;base64,abc"}, "unexpected"),
    ({"sound": "data:"}, "empty"),
    ({"sound": FILE, "language": "xx"}, "unexpected"),
])
def test_a_wrong_file_is_refused_before_the_model(page, ear, question, reason) -> None:
    with one_answer(WRITTEN) as asked:
        status, events = send(page, ear, **question)
    assert (status, asked) == (400, [])
    assert reason in events[0]["error"]


def test_a_large_file_is_refused(page, ear, monkeypatch) -> None:
    monkeypatch.setattr(playground_voice, "MOST_SOUND_BYTES", 10)
    status, events = send(page, ear, sound=FILE)
    assert status == 400
    assert "too large" in events[0]["error"]


@pytest.mark.ac("MLX-177:AC7")
@pytest.mark.parametrize(("answer", "reason"), [
    (httpx.Response(400, json={"detail": "This audio format requires ffmpeg. Install ffmpeg"}), "brew install ffmpeg"),
    (httpx.Response(400, json={"detail": "Audio decode failed: x"}), "Try a WAV or MP3 file"),
    (httpx.Response(504, json={"error": {"code": "gateway_timeout"}}), "took too long"),
    (httpx.Response(503, json={"error": {"code": "model_unavailable"}}), "This model is off"),
    (httpx.Response(200, json={}), "stopped before the end"),
])
def test_a_transcription_error_is_told_in_plain_words(page, ear, answer, reason) -> None:
    with one_answer(answer):
        status, events = send(page, ear, sound=FILE)
    assert (status, len(events)) == (200, 1)
    assert reason in events[0]["error"]


@pytest.mark.ac("MLX-177:AC7")
@pytest.mark.parametrize("content", [b"", b"not a sound"])
def test_a_broken_sound_is_told(page, voice, content) -> None:
    with one_answer(httpx.Response(200, content=content)):
        _status, events = send(page, voice, text="x")
    assert "stopped before the end" in events[0]["error"]


@pytest.mark.ac("MLX-177:AC8")
def test_the_key_stays_between_nadir_and_its_gateway(page, voice, ear, monkeypatch, caplog) -> None:
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", KEY)
    caplog.set_level(logging.DEBUG)
    with one_answer(SPOKEN) as asked:
        _status, events = send(page, voice, text="my secret text")
    with one_answer(WRITTEN) as listened:
        _status, more = send(page, ear, sound=FILE)
    assert asked[0].headers["authorization"] == listened[0].headers["authorization"] == f"Bearer {KEY}"
    assert KEY not in json.dumps(events + more) + page.get("/playground/").content.decode() + caplog.text
    assert "my secret text" not in caplog.text
