"""OpenAI-compatible TTS server (mlx-audio)."""

from __future__ import annotations

import argparse
import logging
import os
import re
import textwrap
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path
from typing import Any, Optional

import numpy as np
import uvicorn
from fastapi import Depends, FastAPI
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from orchestrator import more_voices
from orchestrator import qwen3_tts_voices as qwen3
from orchestrator.audio_models import (
    CHATTERBOX,
    KOKORO,
    LONGEST_DESCRIPTION,
    NEEDS_RECORDING,
    ORPHEUS,
    OTHER,
    QWEN3_TTS,
    VOICE_DESCRIPTION_ENV,
    is_voice_described,
    load_audio_model,
    needs_recording,
    read_audio_model,
    refusal,
    takes_recordings,
)
from orchestrator.fastapi_openapi import OPENAPI_INFERENCE_ERRORS, InferenceApiError, to_http_exception
from orchestrator.inference_auth import require_inference_api_key
from orchestrator.kokoro_tts_utils import (
    OPENAI_TTS_VOICES,
    is_kokoro_voice_id,
    resolve_kokoro_voice,
    resolve_lang_code,
)
from orchestrator.kokoro_voices import KOKORO_VOICES
from orchestrator.personal_voices import OWN_VOICE, read_voices, words_of
from orchestrator.security_utils import public_error_message
from orchestrator.speech_text import phrases_of, trim_silence
from orchestrator.tts_audio_codec import (
    STREAMED_FORMATS,
    TtsFormatError,
    encode_speech_audio,
    iter_encoded_audio_chunks,
    normalize_tts_response_format,
    resolve_tts_response_format,
    stream_speech_audio,
    tts_media_type,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="MLX TTS Server")
_state: dict[str, object] = {}
# MLX belongs to one thread: the model loads and speaks in this one, a request at a time.
_mlx_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-voice")
# Qwen3-TTS stops after 160 seconds of sound: a long text is read part by part.
_LONGEST_PART = 500
_KOKORO_RATE = 24_000
_CHATTERBOX_RATE = 24_000
# Chatterbox stops after 40 seconds of sound, or 32 for Turbo.
_LONGEST_CHATTERBOX_PART = 300
# A described voice changes from one part to the next, and not inside a part: about 100 seconds of sound.
_LONGEST_DESCRIBED_PART = 1200
_END_OF_SENTENCE = re.compile(r"(?<=[.!?…;])\s+|(?<=[。！？；])|\n+")


class SpeechRequest(BaseModel):
    model: str = "default_model"
    input: str
    voice: Optional[str] = None
    # The description of the voice, for a model that has no list of voices.
    instructions: Optional[str] = None
    speed: Optional[float] = Field(default=None, ge=0.25, le=4.0)
    lang_code: Optional[str] = None
    language: Optional[str] = None
    response_format: Optional[str] = None
    stream: bool = False


def _defaults() -> dict[str, object]:
    defaults = _state.get("defaults")
    if isinstance(defaults, dict):
        return defaults
    return {}


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "model": str(_state.get("model_id", ""))}


@app.get("/v1/models")
def list_models() -> dict[str, object]:
    return {
        "object": "list",
        "data": [
            {
                "id": _state.get("model_id", "default_model"),
                "object": "model",
                "created": int(_state.get("created", time.time())),
            }
        ],
    }


def _family() -> str:
    return str(_state.get("family") or KOKORO)


def _personal_voices() -> dict[str, Path]:
    """The voices that the administrator added, by name."""
    return _state.get("personal") or {}


def _own_voices() -> dict[str, object]:
    """The voices of a model that does not have those of Kokoro."""
    voices = _state.get("voices") or ()
    return {
        "object": "list",
        "model": str(_state.get("model_id", "")),
        "default_voice": _defaults().get("voice_id") if voices else None,
        "default_lang_code": _defaults().get("lang_code") if voices else None,
        "openai_voice_mapping": bool(voices),
        "data": [{"id": voice, "name": label, "installed": True} for voice, label in voices],
    }


@app.get("/v1/audio/voices")
def list_voices() -> dict[str, object]:
    if _family() != KOKORO:
        return _own_voices()
    model_path = _state.get("model_path")
    installed: dict[str, str] = {}
    if isinstance(model_path, Path):
        voices_dir = model_path / "voices"
        if voices_dir.is_dir():
            for voice_file in sorted(voices_dir.glob("*.safetensors")):
                installed[voice_file.stem] = voice_file.stem

    default_voice = str(_defaults().get("voice_id", "ff_siwis"))
    default_lang = str(_defaults().get("lang_code", "f"))
    catalog = [
        {
            "id": voice_id,
            "name": label,
            "installed": voice_id in installed,
        }
        for voice_id, label in KOKORO_VOICES
    ] + [{"id": name, "name": name, "installed": True} for name in _personal_voices()]
    return {
        "object": "list",
        "model": str(_state.get("model_id", "")),
        "default_voice": default_voice,
        "default_lang_code": default_lang,
        "openai_voice_mapping": True,
        "data": catalog or [
            {"id": voice_id, "name": voice_id, "installed": True}
            for voice_id in sorted(installed)
        ],
    }


def _validate_speech_voice(raw_voice: str) -> None:
    if is_kokoro_voice_id(raw_voice):
        return
    if raw_voice.lower() in OPENAI_TTS_VOICES:
        return
    raise InferenceApiError(
        400,
        (
            f"Unknown voice '{raw_voice}'. Use a Kokoro id (e.g. ff_siwis) "
            "or an OpenAI voice name (alloy, nova, …)."
        ),
    )


def _samples(audio: Any) -> np.ndarray:
    """Some families give numbers that numpy cannot read, or one more dimension."""
    if "bfloat16" in str(getattr(audio, "dtype", "")):
        import mlx.core as mx

        audio = audio.astype(mx.float32)
    return np.atleast_1d(np.squeeze(np.asarray(audio)))


def _parts(text: str, longest: int = _LONGEST_PART) -> list[str]:
    """The text cut at the ends of its sentences, in parts that the model reads whole."""
    parts: list[str] = []
    for sentence in _END_OF_SENTENCE.split(text):
        for piece in textwrap.wrap(sentence, longest):
            if parts and len(parts[-1]) + len(piece) < longest:
                parts[-1] = f"{parts[-1]} {piece}"
            else:
                parts.append(piece)
    return parts


def _longest_sound(text: str) -> int:
    """Twice the usual length of the sound: the model sometimes goes on after the end of the text.

    A sound has 12.5 tokens a second, about one for each byte of the text in every language.
    """
    return min(100 + 2 * len(text.encode()), 2048)


def _take_voice(model: Any, voice: str) -> None:
    """Chatterbox listens to a recording once, then keeps its voice."""
    kept = _state.setdefault("heard", {OWN_VOICE: getattr(model, "_conds", None)})
    if voice not in kept:
        try:
            kept[voice] = model.prepare_conditionals(str(_personal_voices()[voice]), _CHATTERBOX_RATE) or model._conds
        except Exception as exc:
            logger.exception("A recording cannot be used")
            raise InferenceApiError(500, f"The recording of the voice '{voice}' cannot be used.") from exc
    model._conds = kept[voice]


def _synthesize_other(model: Any, text: str, options: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Speech of a family other than Kokoro."""
    if _family() == CHATTERBOX and "voice" in options:
        _take_voice(model, options["voice"])
        options = {name: value for name, value in options.items() if name != "voice"}
    asked = [(text, options)]
    if _family() == QWEN3_TTS:
        longest = _LONGEST_DESCRIBED_PART if "instruct" in options else _LONGEST_PART
        asked = [(part, options | {"max_tokens": _longest_sound(part)}) for part in _parts(text, longest)]
    if _family() == CHATTERBOX:
        asked = [(part, options) for part in _parts(text, _LONGEST_CHATTERBOX_PART)]
    try:
        results = [result for part, given in asked for result in model.generate(part, **given)]
        sound = [_samples(result.audio) for result in results]
    except Exception as exc:
        logger.exception("Speech synthesis failed")
        reason = "Speech synthesis failed."
        if _family() == OTHER:
            reason += " Nadir was never tried with this kind of model, and only sends it the text."
        raise InferenceApiError(500, reason) from exc
    if not sound:
        raise InferenceApiError(400, "No audio generated.")
    return np.concatenate(sound), int(results[0].sample_rate)


def _own_voice(body: SpeechRequest, default: str) -> dict[str, str]:
    """A voice of the list, or the description of one.

    Raises:
        ValueError: with a message for the app.
    """
    if not _state.get("is_described"):
        voice = qwen3.choose_voice(body.voice, default, _state["voices"])
        recording = _personal_voices().get(voice)
        if recording is None:
            return {"voice": voice}
        words = words_of(recording)
        # With the words of the recording, the voice is closer.
        return {"ref_audio": str(recording)} | ({"ref_text": words} if words else {})
    description = (body.instructions or "").strip() or str(_defaults().get("description") or "").strip()
    if not description:
        raise ValueError(
            "This model needs the description of a voice. Send it in 'instructions', "
            "or write it in the options of the model, in Nadir."
        )
    if len(description) > LONGEST_DESCRIPTION:
        raise ValueError(f"The description of the voice is too long: {LONGEST_DESCRIPTION} characters at most.")
    return {"instruct": description}


def _chatterbox_options(body: SpeechRequest, voice: str, language: str) -> dict[str, str]:
    """Without added voices, the one that the app asks is ignored: the model has only one.

    Raises:
        ValueError: with a message for the app.
    """
    voices = _state.get("voices")
    options = {"voice": qwen3.choose_voice(body.voice, voice, voices)} if voices else {}
    if more_voices.languages_of(_state["model_path"]):
        options["lang_code"] = more_voices.choose_language(body.lang_code or body.language, language)
    return options


def _speech_options(body: SpeechRequest) -> dict[str, str]:
    """What a family other than Kokoro gets with the text. Nothing when it was never tried."""
    model_path = _state["model_path"]
    voice, language = (str(_defaults().get(name) or "") for name in ("voice_id", "lang_code"))
    if _family() not in (CHATTERBOX, ORPHEUS, QWEN3_TTS):
        return {}
    try:
        if _family() == CHATTERBOX:
            return _chatterbox_options(body, voice, language)
        if _family() == ORPHEUS:
            voices = more_voices.ORPHEUS_VOICES
            return {"voice": qwen3.choose_voice(body.voice, voice, voices, more_voices.ORPHEUS_MAN)}
        return {
            **_own_voice(body, voice),
            "lang_code": qwen3.choose_language(
                body.lang_code or body.language, language, qwen3.languages_of(model_path)
            ),
        }
    except ValueError as exc:
        raise InferenceApiError(400, str(exc)) from exc


def _synthesize_speech(
    model: object,
    *,
    text: str,
    voice: str,
    speed: float,
    lang_code: str,
) -> np.ndarray:
    try:
        results = list(model.generate(text, voice=voice, speed=speed, lang_code=lang_code))
        sound = [_samples(result.audio) for result in results]
    except Exception as exc:
        message = str(exc)
        if "Failed to open file" in message and ".safetensors" in message:
            raise InferenceApiError(
                400,
                (
                    f"Kokoro voice '{Path(voice).stem}' is not available for lang '{lang_code}'. "
                    "Pick a voice from GET /v1/audio/voices (e.g. ff_siwis for French)."
                ),
            ) from exc
        raise InferenceApiError(
            500,
            public_error_message(exc, fallback="Speech synthesis failed."),
        ) from exc

    if not sound:
        raise InferenceApiError(400, "No audio generated.")
    return np.concatenate(sound)


def _speech_audio_response(
    sounds: Iterator[np.ndarray],
    sample_rate: int,
    response_format: str,
    *,
    stream: bool = False,
) -> Response | StreamingResponse:
    headers = {"Content-Disposition": f"attachment; filename=speech.{response_format}"}
    # The first sound is made before the answer starts: an error can still have its own status.
    sounds = chain([next(sounds)], sounds)
    try:
        if stream and response_format in STREAMED_FORMATS:
            return StreamingResponse(
                stream_speech_audio(sounds, sample_rate, response_format),
                media_type=tts_media_type(response_format),
                headers=headers,
            )
        encoded, media_type = encode_speech_audio(np.concatenate(list(sounds)), sample_rate, response_format)
    except (RuntimeError, ValueError) as exc:
        raise InferenceApiError(400, str(exc)) from exc

    if stream:
        return StreamingResponse(
            iter_encoded_audio_chunks(encoded),
            media_type=media_type,
            headers=headers,
        )
    return Response(content=encoded, media_type=media_type, headers=headers)


@app.post(
    "/v1/audio/speech",
    dependencies=[Depends(require_inference_api_key)],
    responses=OPENAPI_INFERENCE_ERRORS,
)
def create_speech(body: SpeechRequest) -> Response:
    try:
        return _create_speech(body)
    except InferenceApiError as exc:
        raise to_http_exception(exc) from exc


def _create_speech(body: SpeechRequest) -> Response:
    model = _state.get("model")
    if model is None:
        raise InferenceApiError(503, "TTS model not loaded.")

    text = body.input.strip()
    if not text:
        raise InferenceApiError(400, "input must not be empty.")
    try:
        response_format = resolve_tts_response_format(
            body.response_format,
            _defaults().get("response_format"),
        )
    except TtsFormatError as exc:
        raise InferenceApiError(400, str(exc)) from exc

    if _family() == KOKORO:
        sounds, sample_rate = _speak_with_kokoro(model, text, body), _KOKORO_RATE
    else:
        work = _mlx_worker.submit(_synthesize_other, model, text, _speech_options(body))
        audio, sample_rate = work.result()
        sounds = iter([audio])
    return _speech_audio_response(sounds, sample_rate, response_format, stream=body.stream)


def _speak_with_kokoro(model: object, text: str, body: SpeechRequest) -> Iterator[np.ndarray]:
    """The sound of each phrase, when it is asked. The first one always has words."""
    defaults = _defaults()
    personal = {name.lower(): path for name, path in _personal_voices().items()}
    recorded = personal.get((body.voice or str(defaults.get("voice_id") or "")).strip().lower())
    if body.voice and not recorded:
        _validate_speech_voice(body.voice.strip())

    lang_code = resolve_lang_code(
        body.lang_code,
        body.language,
        str(defaults.get("lang_code") or "f"),
    )
    voice, remap_note = resolve_kokoro_voice(
        body.voice,
        lang_code,
        str(defaults.get("voice_id") or "") or None,
    )
    if recorded:
        voice = str(recorded)
    elif remap_note:
        logger.info(remap_note)

    speed = float(body.speed if body.speed is not None else defaults.get("speaking_rate", 1.0))
    phrases = phrases_of(text, speed)
    if not phrases:
        raise InferenceApiError(400, "input has no words to read.")
    for rank, (pause, phrase) in enumerate(phrases):
        silence = np.zeros(int(pause * _KOKORO_RATE), dtype=np.float32)
        if not phrase:
            yield silence
            continue
        sound = _mlx_worker.submit(
            _synthesize_speech, model, text=phrase, voice=voice, speed=speed, lang_code=lang_code
        ).result()
        trimmed = trim_silence(sound, _KOKORO_RATE, start=bool(rank or pause), end=rank < len(phrases) - 1)
        yield np.concatenate([silence, trimmed])


def _use_own_voices(model_path: Path) -> None:
    """The voices of the model, and its own defaults in place of those of Kokoro."""
    voices = more_voices.voices_of(_family(), model_path, _personal_voices())
    _state["voices"] = voices
    defaults = _defaults()
    if voices and defaults.get("voice_id") not in dict(voices):
        first = None if _family() == QWEN3_TTS else voices[0][0]
        defaults["voice_id"] = qwen3.choose_voice(None, first, voices)
    if _family() == QWEN3_TTS:
        defaults["lang_code"] = qwen3.choose_language(
            str(defaults.get("lang_code") or ""), None, qwen3.languages_of(model_path)
        )


def _read_personal_voices(folder: str | None, model_path: Path) -> dict[str, Path]:
    """The voices of the folder given in the options. Each file that is not one is in the log, with the reason.

    Raises:
        SystemExit: when the model cannot speak without one.
    """
    voices, problems = read_voices(folder, model_path) if folder else ({}, [])
    for problem in problems:
        print(f"Voice left out: {problem}")
    if not voices and needs_recording(model_path):
        raise SystemExit(NEEDS_RECORDING)
    return voices


def _verify_kokoro_dependencies() -> None:
    """Fail fast when misaki extras required for Kokoro G2P are missing."""
    try:
        import misaki.espeak  # noqa: F401
        import misaki.en  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Kokoro TTS requires misaki with English/espeak extras. "
            "Install in the Nadir MLX venv: pip install 'misaki[en]==0.9.4' "
            "(or pip install --no-deps -r requirements.txt), then restart the TTS server."
        ) from exc


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLX TTS server")
    parser.add_argument("--model", required=True, help="Local path to the voice model")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=11400)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--default-voice", default="ff_siwis")
    parser.add_argument("--voices-path", default=None, help="Folder of the voices added by the administrator")
    parser.add_argument("--default-speed", type=float, default=1.0)
    parser.add_argument("--default-lang-code", default="f")
    parser.add_argument(
        "--default-response-format",
        default=None,
        help="Default audio codec (from server_config advanced.response_format)",
    )
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("TQDM_DISABLE", "1")
    args = _parse_args()
    model_path = Path(args.model).resolve()
    if not model_path.is_dir():
        raise SystemExit(f"Model path not found: {model_path}")

    audio_model = read_audio_model(model_path)
    if audio_model is None or audio_model.mode != "TTS":
        raise SystemExit(f"Unsupported TTS model at {model_path}. Expected an mlx-audio checkpoint.")
    if reason := refusal(model_path):
        raise SystemExit(reason)
    if audio_model.family == KOKORO:
        _verify_kokoro_dependencies()
    try:
        default_response_format = normalize_tts_response_format(
            args.default_response_format or "wav",
        )
    except TtsFormatError as exc:
        raise SystemExit(str(exc)) from exc

    personal = _read_personal_voices(args.voices_path, model_path)
    print(f"Loading {audio_model.engine_type} TTS model from {model_path} ...")
    copies_voices = bool(personal) and takes_recordings(model_path)
    _state["model"] = _mlx_worker.submit(
        load_audio_model, model_path, audio_model, copies_voices=copies_voices
    ).result()
    _state["personal"] = personal
    _state["family"] = audio_model.family
    _state["model_path"] = model_path
    _state["model_id"] = args.model_id or model_path.name
    _state["created"] = time.time()
    _state["defaults"] = {
        "voice_id": args.default_voice,
        "speaking_rate": args.default_speed,
        "lang_code": args.default_lang_code,
        "response_format": default_response_format,
        "description": os.environ.get(VOICE_DESCRIPTION_ENV, ""),
    }
    _state["is_described"] = is_voice_described(model_path)
    if audio_model.family != KOKORO:
        _use_own_voices(model_path)

    print(f"MLX TTS server ready on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
