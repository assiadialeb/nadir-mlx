"""OpenAI-compatible STT server (Whisper / Parakeet via mlx-audio)."""

from __future__ import annotations

import argparse
import io
import logging
import os
import time
from pathlib import Path
from typing import Annotated, Any, Optional

import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel

from orchestrator.fastapi_openapi import OPENAPI_INFERENCE_ERRORS, InferenceApiError, to_http_exception
from orchestrator.inference_auth import require_inference_api_key
from orchestrator.security_utils import public_error_message
from orchestrator.stt_backends import SttBackend, detect_stt_backend
from orchestrator.stt_streaming import (
    SSE_MEDIA_TYPE,
    build_generate_kwargs,
    encode_sse_event,
    iter_transcription_sse,
)
from orchestrator.stt_response_formats import (
    SttFormatError,
    normalize_stt_response_format,
    render_stt_response_body,
    segments_duration_seconds,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="MLX STT Server")
_state: dict[str, object] = {}


class TranscriptionDefaults(BaseModel):
    language: Optional[str] = None
    chunk_duration: float = 30.0


def _defaults() -> TranscriptionDefaults:
    raw = _state.get("defaults")
    if isinstance(raw, TranscriptionDefaults):
        return raw
    if isinstance(raw, dict):
        return TranscriptionDefaults(**raw)
    return TranscriptionDefaults()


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


def _active_backend() -> SttBackend:
    raw = _state.get("backend", "whisper")
    if raw in ("whisper", "parakeet"):
        return raw  # type: ignore[return-value]
    return "whisper"


def _decode_uploaded_audio(audio_bytes: bytes) -> np.ndarray:
    """Decode uploaded audio to mono 16 kHz float32 for mlx-audio STT."""
    from mlx_audio.audio_io import read as audio_read
    from mlx_audio.stt.utils import SAMPLE_RATE, resample_audio

    try:
        audio, sample_rate = audio_read(io.BytesIO(audio_bytes), always_2d=False)
    except Exception as exc:
        message = str(exc)
        if "ffmpeg" in message.lower():
            raise InferenceApiError(
                400,
                (
                    "This audio format requires ffmpeg. Install ffmpeg "
                    "(brew install ffmpeg) or upload WAV/MP3 decodable by miniaudio."
                ),
            ) from exc
        raise InferenceApiError(400, f"Audio decode failed: {message}") from exc

    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        waveform = resample_audio(waveform, sample_rate, SAMPLE_RATE)
    return np.asarray(waveform, dtype=np.float32)


def _waveform_for_backend(waveform: np.ndarray, backend: SttBackend) -> object:
    """Parakeet expects an mx.array; Whisper accepts numpy."""
    if backend != "parakeet":
        return waveform
    import mlx.core as mx

    return mx.array(waveform)


def _transcription_payload_from_result(result: object, *, task: str) -> dict[str, Any]:
    if hasattr(result, "text"):
        segments = list(getattr(result, "segments", None) or [])
        language = getattr(result, "language", None)
        text = str(result.text).strip()
        return {
            "text": text,
            "language": language,
            "task": task,
            "duration": segments_duration_seconds(segments),
            "segments": segments,
        }
    if isinstance(result, dict):
        payload = dict(result)
        payload.setdefault("task", task)
        payload.setdefault("segments", [])
        payload.setdefault("duration", segments_duration_seconds(list(payload["segments"])))
        return payload
    if hasattr(result, "__iter__") and not isinstance(result, str):
        chunks = list(result)
        if chunks and hasattr(chunks[-1], "text"):
            return _transcription_payload_from_result(chunks[-1], task=task)
        text = "".join(str(chunk) for chunk in chunks)
        return {"text": text, "task": task, "segments": [], "duration": 0.0}
    return {"text": str(result), "task": task, "segments": [], "duration": 0.0}


def _parse_optional_float(raw: Optional[str], field_name: str) -> Optional[float]:
    if raw is None or not str(raw).strip():
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise InferenceApiError(
            400,
            f"Invalid {field_name}: expected a number.",
        ) from exc


def _parse_word_timestamps(raw: Optional[str]) -> bool:
    if raw is None or not str(raw).strip():
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _run_transcription(
    stt_model: object,
    waveform: np.ndarray,
    *,
    task: str,
    effective_language: Optional[str],
    effective_chunk: float,
    word_timestamps: bool,
    prompt: Optional[str],
    temperature: Optional[float],
    backend: SttBackend,
) -> dict[str, Any]:
    generate_kwargs = build_generate_kwargs(
        task=task,
        effective_language=effective_language,
        effective_chunk=effective_chunk,
        word_timestamps=word_timestamps,
        prompt=prompt,
        temperature=temperature,
        stream=False,
        backend=backend,
    )

    model_input = _waveform_for_backend(waveform, backend)
    result = stt_model.generate(model_input, **generate_kwargs)
    return _transcription_payload_from_result(result, task=task)


def _build_stt_response(payload: dict[str, Any], response_format: str) -> Response:
    try:
        body, media_type = render_stt_response_body(payload, response_format)
    except SttFormatError as exc:
        raise InferenceApiError(400, str(exc)) from exc

    if isinstance(body, dict):
        return JSONResponse(body, media_type=media_type)
    if media_type.startswith("text/plain"):
        return PlainTextResponse(str(body), media_type=media_type)
    return Response(content=str(body), media_type=media_type)


async def _create_stt_response(
    *,
    file: UploadFile,
    task: str,
    language: Optional[str],
    response_format: str,
    chunk_duration: Optional[float],
    word_timestamps: bool,
    prompt: Optional[str],
    temperature: Optional[float],
) -> Response:
    stt_model = _state.get("model")
    if stt_model is None:
        raise InferenceApiError(503, "STT model not loaded.")

    try:
        normalized_format = normalize_stt_response_format(response_format)
    except SttFormatError as exc:
        raise InferenceApiError(400, str(exc)) from exc

    defaults = _defaults()
    effective_language = language or defaults.language
    effective_chunk = chunk_duration if chunk_duration is not None else defaults.chunk_duration

    audio_bytes = await file.read()
    if not audio_bytes:
        raise InferenceApiError(400, "Empty audio file.")

    backend = _active_backend()
    try:
        waveform = _decode_uploaded_audio(audio_bytes)
        payload = _run_transcription(
            stt_model,
            waveform,
            task=task,
            effective_language=effective_language,
            effective_chunk=effective_chunk,
            word_timestamps=word_timestamps,
            prompt=prompt,
            temperature=temperature,
            backend=backend,
        )
    except InferenceApiError:
        raise
    except Exception as exc:
        raise InferenceApiError(
            500,
            public_error_message(exc, fallback="Transcription failed."),
        ) from exc

    return _build_stt_response(payload, normalized_format)


async def _create_stt_stream_response(
    *,
    file: UploadFile,
    task: str,
    language: Optional[str],
    chunk_duration: Optional[float],
    word_timestamps: bool,
    prompt: Optional[str],
    temperature: Optional[float],
) -> StreamingResponse:
    stt_model = _state.get("model")
    if stt_model is None:
        raise InferenceApiError(503, "STT model not loaded.")

    defaults = _defaults()
    effective_language = language or defaults.language
    effective_chunk = chunk_duration if chunk_duration is not None else defaults.chunk_duration
    backend = _active_backend()

    audio_bytes = await file.read()
    if not audio_bytes:
        raise InferenceApiError(400, "Empty audio file.")

    try:
        waveform = _decode_uploaded_audio(audio_bytes)
        model_input = _waveform_for_backend(waveform, backend)
    except InferenceApiError:
        raise
    except Exception as exc:
        raise InferenceApiError(
            500,
            public_error_message(exc, fallback="Audio decode failed."),
        ) from exc

    def event_stream():
        try:
            yield from iter_transcription_sse(
                stt_model,
                model_input,
                task=task,
                effective_language=effective_language,
                effective_chunk=effective_chunk,
                word_timestamps=word_timestamps,
                prompt=prompt,
                temperature=temperature,
                payload_from_result=_transcription_payload_from_result,
                backend=backend,
            )
        except Exception:
            logger.exception("Live transcription failed")
            yield encode_sse_event(
                "error",
                {
                    "object": "stt.transcript.error",
                    "message": "Transcription failed.",
                },
            )

    return StreamingResponse(event_stream(), media_type=SSE_MEDIA_TYPE)


@app.post(
    "/v1/audio/transcriptions",
    response_model=None,
    dependencies=[Depends(require_inference_api_key)],
    responses=OPENAPI_INFERENCE_ERRORS,
)
async def create_transcription(
    file: Annotated[UploadFile, File()],
    model: Annotated[str, Form()] = "default_model",
    language: Annotated[Optional[str], Form()] = None,
    response_format: Annotated[str, Form()] = "json",
    chunk_duration: Annotated[Optional[float], Form()] = None,
    word_timestamps: Annotated[Optional[str], Form()] = None,
    prompt: Annotated[Optional[str], Form()] = None,
    temperature: Annotated[Optional[str], Form()] = None,
) -> Response:
    try:
        return await _create_stt_response(
            file=file,
            task="transcribe",
            language=language,
            response_format=response_format,
            chunk_duration=chunk_duration,
            word_timestamps=_parse_word_timestamps(word_timestamps),
            prompt=prompt,
            temperature=_parse_optional_float(temperature, "temperature"),
        )
    except InferenceApiError as exc:
        raise to_http_exception(exc) from exc


@app.post(
    "/v1/audio/translations",
    response_model=None,
    dependencies=[Depends(require_inference_api_key)],
    responses=OPENAPI_INFERENCE_ERRORS,
)
async def create_translation(
    file: Annotated[UploadFile, File()],
    model: Annotated[str, Form()] = "default_model",
    response_format: Annotated[str, Form()] = "json",
    chunk_duration: Annotated[Optional[float], Form()] = None,
    word_timestamps: Annotated[Optional[str], Form()] = None,
    prompt: Annotated[Optional[str], Form()] = None,
    temperature: Annotated[Optional[str], Form()] = None,
) -> Response:
    try:
        if _active_backend() != "whisper":
            raise InferenceApiError(
                400,
                "Audio translation is only supported for Whisper STT models.",
            )
        return await _create_stt_response(
            file=file,
            task="translate",
            language=None,
            response_format=response_format,
            chunk_duration=chunk_duration,
            word_timestamps=_parse_word_timestamps(word_timestamps),
            prompt=prompt,
            temperature=_parse_optional_float(temperature, "temperature"),
        )
    except InferenceApiError as exc:
        raise to_http_exception(exc) from exc


@app.post(
    "/v1/audio/transcriptions/stream",
    response_model=None,
    dependencies=[Depends(require_inference_api_key)],
    responses=OPENAPI_INFERENCE_ERRORS,
)
async def create_transcription_stream(
    file: Annotated[UploadFile, File()],
    model: Annotated[str, Form()] = "default_model",
    language: Annotated[Optional[str], Form()] = None,
    chunk_duration: Annotated[Optional[float], Form()] = None,
    word_timestamps: Annotated[Optional[str], Form()] = None,
    prompt: Annotated[Optional[str], Form()] = None,
    temperature: Annotated[Optional[str], Form()] = None,
) -> StreamingResponse:
    try:
        return await _create_stt_stream_response(
            file=file,
            task="transcribe",
            language=language,
            chunk_duration=chunk_duration,
            word_timestamps=_parse_word_timestamps(word_timestamps),
            prompt=prompt,
            temperature=_parse_optional_float(temperature, "temperature"),
        )
    except InferenceApiError as exc:
        raise to_http_exception(exc) from exc


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLX STT server (Whisper / Parakeet)")
    parser.add_argument("--model", required=True, help="Local path to STT checkpoint")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=11400)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--default-language", default=None)
    parser.add_argument("--default-chunk-duration", type=float, default=30.0)
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("TQDM_DISABLE", "1")
    args = _parse_args()
    model_path = Path(args.model).resolve()
    if not model_path.is_dir():
        raise SystemExit(f"Model path not found: {model_path}")

    backend = detect_stt_backend(model_path)
    if backend is None:
        raise SystemExit(
            f"Unsupported STT model at {model_path}. "
            "Expected a Whisper or Parakeet mlx-audio checkpoint."
        )

    print(f"Loading {backend} STT model from {model_path} ...")
    from mlx_audio.utils import load_model

    if backend == "whisper":
        from orchestrator.whisper_assets import ensure_whisper_hf_assets

        ensure_whisper_hf_assets(model_path)

    model = load_model(str(model_path))
    _state["model"] = model
    _state["backend"] = backend
    _state["model_id"] = args.model_id or model_path.name
    _state["created"] = time.time()
    _state["defaults"] = TranscriptionDefaults(
        language=args.default_language,
        chunk_duration=args.default_chunk_duration,
    )

    print(f"MLX STT server ready on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
