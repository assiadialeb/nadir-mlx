"""Kokoro reads by phrases, with pauses, and its sound leaves as it is made (MLX-315)."""

from __future__ import annotations

import asyncio
import struct
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from orchestrator import tts_audio_codec, tts_server
from orchestrator.speech_text import phrases_of, without_markdown
from orchestrator.tts_audio_codec import stream_speech_audio
from orchestrator.tts_server import SpeechRequest

pytestmark = pytest.mark.ticket("MLX-315")

RATE = 24000
SENTENCE = "Une phrase assez longue pour un essai."


class Kokoro:
    """Half a second of voice between two silences of 0.4 second, as the real one."""

    def __init__(self, fails_at: str = "") -> None:
        self.read, self.fails_at = [], fails_at

    def generate(self, text, **_options):
        if self.fails_at and self.fails_at in text:
            raise RuntimeError("no more memory")
        self.read.append(text)
        silence = np.zeros(int(0.4 * RATE), dtype=np.float32)
        voice = np.full(int(0.5 * RATE), 0.5, dtype=np.float32)
        return [SimpleNamespace(audio=np.concatenate([silence, voice, silence]), sample_rate=RATE)]


@pytest.fixture
def ask(monkeypatch):
    """Asks the voice server, without a port and without an encoder: the file is its samples."""
    monkeypatch.setattr(tts_server, "encode_speech_audio", lambda sound, _rate, kind: (sound.tobytes(), f"audio/{kind}"))

    def send(model, text, **options):
        monkeypatch.setattr(tts_server, "_state", {"model": model, "family": "kokoro", "defaults": {"voice_id": "ff_siwis"}})
        return tts_server.create_speech(SpeechRequest(input=text, **options))

    return send


def seconds(answer) -> float:
    return len(answer.body) / 4 / RATE


# --- The text ---


@pytest.mark.ac("MLX-315:AC1")
def test_the_text_is_cut_at_the_ends_of_its_sentences() -> None:
    phrases = [phrase for _pause, phrase in phrases_of(" ".join([SENTENCE] * 12))]
    assert len(phrases) == 3
    assert all(len(phrase) <= 200 and phrase.endswith(".") for phrase in phrases)
    assert " ".join(phrases) == " ".join([SENTENCE] * 12)
    long_one = "mot " * 80 + "fin."
    assert phrases_of(f"Oui. {long_one}")[1][1] == long_one, "a long sentence stays whole"
    names = "Le docteur a vu " + "M. Dupont, " * 25 + "puis il est parti."
    assert [phrase for _pause, phrase in phrases_of(names)] == [names]


@pytest.mark.ac("MLX-315:AC2")
@pytest.mark.parametrize(("written", "read"), [
    ("# Un titre", "Un titre"),
    ("**Gras**, *penché*, __gras__, _penché_, ~~barré~~ et `code`.", "Gras, penché, gras, penché, barré et code."),
    ("- un\n* deux\n> trois", "un\ndeux\ntrois"),
    ("Voir [la page](https://a.fr/b_c) et ![le plan](plan.png).", "Voir la page et le plan."),
    ("```python\nx\n```", "\nx\n"),
    ("| a | b |\n|---|---|\n| 1 | 2 |", " a, b \n\n 1, 2 "),
    ("3*4, 3 * 4, nom_de_fichier et -5", "3*4, 3 * 4, nom_de_fichier et -5"),
    ("[Kokoro](/kˈOkəɹO/)", "[Kokoro](/kˈOkəɹO/)"),
])
def test_the_signs_of_markdown_are_not_read(written, read) -> None:
    assert without_markdown(written) == read


@pytest.mark.ac("MLX-315:AC3")
def test_the_silences_between_the_phrases() -> None:
    assert phrases_of("Un. [pause:1.5s] Deux.\nTrois. [PAUSE:99s]") == [(0.0, "Un."), (1.5, "Deux."), (0.7, "Trois."), (10.0, "")]
    assert phrases_of("[pause:1s][pause:2s]Un\nDeux", speed=2) == [(3.0, "Un"), (0.35, "Deux")]
    assert phrases_of("[pause:1s] ***") == []


# --- The sound ---


@pytest.mark.ac("MLX-315:AC3")
def test_a_pause_lasts_what_is_asked(ask) -> None:
    kokoro = Kokoro()
    without, with_pause = (seconds(ask(kokoro, text)) for text in ("Un.\nDeux.", "Un. [pause:2.7s] Deux."))
    assert kokoro.read == ["Un.", "Deux.", "Un.", "Deux."]
    assert with_pause - without == pytest.approx(2.0, abs=0.001)
    # Two voices, the silence before the first and after the last, the one of a new line, and two margins.
    assert without == pytest.approx(0.5 * 2 + 0.4 * 2 + 0.7 + 0.06, abs=0.001)


@pytest.mark.ac("MLX-315:AC5")
def test_without_stream_the_file_is_whole(ask) -> None:
    answer = ask(Kokoro(), "Un.", response_format="flac")
    assert (answer.media_type, answer.headers["content-disposition"]) == ("audio/flac", "attachment; filename=speech.flac")
    assert seconds(answer) == pytest.approx(1.3)


@pytest.mark.ac("MLX-315:AC2")
def test_a_text_without_words_is_refused(ask) -> None:
    with pytest.raises(HTTPException, match="no words"):
        ask(Kokoro(), "*** ---", stream=True)


async def first_bytes(answer, count: int) -> list[bytes]:
    chunks = answer.body_iterator
    return [await anext(chunks) for _ in range(count)]


@pytest.mark.ac("MLX-315:AC4")
@pytest.mark.parametrize(("kind", "count"), [("wav", 2), ("pcm", 1)])
def test_the_first_sound_leaves_before_the_end(ask, kind, count) -> None:
    kokoro = Kokoro()
    answer = ask(kokoro, "Un.\nDeux.\nTrois.", stream=True, response_format=kind)
    chunks = asyncio.run(first_bytes(answer, count))
    assert kokoro.read == ["Un."]
    assert np.frombuffer(chunks[-1], dtype=np.int16).max() == 16383
    if kind == "wav":
        assert (chunks[0][:4], chunks[0][8:16], chunks[0][36:40], len(chunks[0])) == (b"RIFF", b"WAVEfmt ", b"data", 44)
        assert struct.unpack("<HHIIHH", chunks[0][20:36]) == (1, 1, RATE, RATE * 2, 2, 16)


@pytest.mark.ac("MLX-315:AC4")
def test_the_first_error_keeps_its_status(ask) -> None:
    with pytest.raises(HTTPException, match="Speech synthesis failed|no more memory") as raised:
        ask(Kokoro(fails_at="Un"), "Un.\nDeux.", stream=True)
    assert raised.value.status_code == 500


@pytest.fixture
def encoder(tmp_path, monkeypatch):
    """In place of ffmpeg: what comes in goes out."""
    program = tmp_path / "encoder"
    program.write_text("#!/bin/sh\nexec cat\n")
    program.chmod(0o755)
    monkeypatch.setattr(tts_audio_codec.shutil, "which", lambda _name: str(program))


@pytest.mark.ac("MLX-315:AC4")
def test_an_mp3_leaves_before_the_end(encoder) -> None:
    has_first = threading.Event()

    def sounds():
        yield np.full(10, 0.5, dtype=np.float32)
        assert has_first.wait(10), "the first sound did not leave"
        yield np.full(20, 0.5, dtype=np.float32)

    stream = stream_speech_audio(sounds(), RATE, "mp3")
    received = len(next(stream))
    has_first.set()
    assert received == 20
    assert received + sum(len(chunk) for chunk in stream) == 60


@pytest.mark.ac("MLX-315:AC4")
def test_an_mp3_that_fails_or_is_left_stops(encoder) -> None:
    def sounds():
        yield np.zeros(10, dtype=np.float32)
        raise RuntimeError("no more memory")

    with pytest.raises(RuntimeError, match="no more memory"):
        list(stream_speech_audio(sounds(), RATE, "mp3"))
    left = stream_speech_audio((np.zeros(10, dtype=np.float32) for _ in range(3)), RATE, "mp3")
    next(left)
    left.close()
    assert "mp3-feeder" not in {thread.name for thread in threading.enumerate()}


@pytest.mark.ac("MLX-315:AC4")
def test_without_ffmpeg_an_mp3_is_refused(ask, monkeypatch) -> None:
    monkeypatch.setattr(tts_audio_codec.shutil, "which", lambda _name: None)
    with pytest.raises(HTTPException, match="ffmpeg is required") as raised:
        ask(Kokoro(), "Un.", stream=True, response_format="mp3")
    assert raised.value.status_code == 400


@pytest.mark.ac("MLX-315:AC4")
def test_the_other_formats_come_whole_in_chunks(ask) -> None:
    kokoro = Kokoro()
    answer = ask(kokoro, "Un.\nDeux.", stream=True, response_format="opus")
    asyncio.run(first_bytes(answer, 1))
    assert kokoro.read == ["Un.", "Deux."]
