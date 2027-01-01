"""Voice of the Playground: a text becomes a sound, a sound becomes a text (MLX-177)."""

from __future__ import annotations

import base64
import io
import wave
from collections.abc import Iterator
from itertools import groupby
from typing import Any

import httpx

from orchestrator.audio_models import LONGEST_DESCRIPTION
from orchestrator.kokoro_voices import KOKORO_LANG_CODES, KOKORO_VOICES
from orchestrator.models import InferenceInstance
from orchestrator.playground import model_alias, number_between
from orchestrator.playground_work import do_work
from orchestrator.voice_options import has_described_voice, voices_beside_kokoro, voices_of

# Languages of the voices, each with its (id, name).
VOICES = [
    (dict(KOKORO_LANG_CODES)[code], [
        (voice, f"{voice[3:].capitalize()} ({'woman' if voice[1] == 'f' else 'man'})") for voice, _label in voices
    ])
    for code, voices in groupby(KOKORO_VOICES, key=lambda voice: voice[0][0])
]
LANGUAGES = [
    ("ar", "Arabic"), ("zh", "Chinese"), ("nl", "Dutch"), ("en", "English"), ("fr", "French"), ("de", "German"),
    ("it", "Italian"), ("ja", "Japanese"), ("pt", "Portuguese"), ("es", "Spanish"),
]
MOST_SOUND_BYTES = 25 * 1024 * 1024
# To start from, for a model whose voice is described.
# The age, the origin and the pitch: without them, a "young man" can get the voice of a woman.
DESCRIPTIONS = (
    "Female, 40 years old, alto voice, calm and composed, natural pace.",
    "Male, 25 years old, native French speaker from Paris, baritone voice, cheerful, natural pace.",
    "Femme de 40 ans, Française née à Paris, voix d'alto, ton calme et posé, rythme naturel.",
)
_LONGEST_TEXT = 5000
_TOO_LONG = "The model took too long. Try again with less."
_UNEXPECTED = "The page sent an unexpected message. Reload it."


def speech_request(data: dict[str, Any], instance: InferenceInstance) -> dict[str, Any]:
    """The text to say, for the gateway.

    Raises:
        ValueError: with a message for the user.
    """
    text = str(data.get("text") or "").strip()
    if not text:
        raise ValueError("Write a text first.")
    if len(text) > _LONGEST_TEXT:
        raise ValueError(f"This text is too long: {_LONGEST_TEXT} characters at most.")
    # Every browser plays WAV, and it needs no other program.
    request: dict[str, Any] = {"model": model_alias(instance), "input": text, "response_format": "wav"}
    if has_described_voice(instance):
        return {**request, **_description(data)}
    voice = data.get("voice") or ""
    own = voices_of(instance)
    is_added = voice in voices_beside_kokoro(instance)
    if voice:
        if not is_added and voice not in dict(KOKORO_VOICES if own is None else own):
            raise ValueError(_UNEXPECTED)
        request["voice"] = voice
    if own is not None:
        # Only Kokoro has a speed, and a language for each voice.
        return request
    if voice and not is_added:
        # The first letter of a voice is the language that it speaks.
        request["lang_code"] = voice[0]
    speed = number_between(data.get("speed"), "The speed", 0.25, 4)
    return request if speed is None else {**request, "speed": speed}


def _description(data: dict[str, Any]) -> dict[str, str]:
    """The voice that the user wants, or nothing for the one of the options of the model."""
    description = str(data.get("description") or "").strip()
    if len(description) > LONGEST_DESCRIPTION:
        raise ValueError(f"This description is too long: {LONGEST_DESCRIPTION} characters at most.")
    return {"instructions": description} if description else {}


def speak(request: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Empty events while the model works, then ``sound`` with ``done``, or ``error``."""
    return do_work("/v1/audio/speech", {"json": request}, _sound, _explain)


def _sound(answer: httpx.Response) -> dict[str, Any]:
    try:
        with wave.open(io.BytesIO(answer.content)) as sound:
            seconds = sound.getnframes() / sound.getframerate()
    except (wave.Error, EOFError, ZeroDivisionError) as error:
        raise ValueError("not a WAV file") from error
    encoded = base64.b64encode(answer.content).decode()
    return {"sound": f"data:audio/wav;base64,{encoded}", "done": {"sound_seconds": round(seconds, 1)}}


def sound_request(data: dict[str, Any], instance: InferenceInstance) -> dict[str, Any]:
    """The sound file to transcribe, for the gateway.

    Raises:
        ValueError: with a message for the user.
    """
    header, _, encoded = str(data.get("sound") or "").partition(";base64,")
    language = data.get("language") or ""
    if not header.startswith("data:") or language not in {"", *dict(LANGUAGES)}:
        raise ValueError(_UNEXPECTED)
    try:
        content = base64.b64decode(encoded, validate=True)
    except ValueError as error:
        raise ValueError(_UNEXPECTED) from error
    if not content:
        raise ValueError("This file is empty.")
    if len(content) > MOST_SOUND_BYTES:
        raise ValueError(f"This file is too large: {MOST_SOUND_BYTES // 1024 // 1024} MB at most.")
    fields = {"model": model_alias(instance), "response_format": "verbose_json"}
    if language:
        fields["language"] = language
    # The name of the file is not needed: it stays in the page.
    return {"data": fields, "files": {"file": ("sound", content, "application/octet-stream")}}


def transcribe(request: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Empty events while the model works, then ``transcript`` with ``done``, or ``error``."""
    return do_work("/v1/audio/transcriptions", request, _transcript, _explain)


def _transcript(answer: httpx.Response) -> dict[str, Any]:
    result = answer.json()
    seconds = result.get("duration")
    return {
        "transcript": str(result["text"]).strip(),
        "done": {"sound_seconds": round(seconds, 1)} if seconds else {},
    }


def _explain(answer: httpx.Response) -> str | None:
    if answer.status_code == httpx.codes.GATEWAY_TIMEOUT:
        return _TOO_LONG
    if "ffmpeg" in answer.text:
        return (
            "This kind of file needs ffmpeg, which Nadir did not find. "
            "Use a WAV or MP3 file, or install it: brew install ffmpeg."
        )
    if "Audio decode failed" in answer.text:
        return "This file cannot be read as a sound. Try a WAV or MP3 file."
    return None
