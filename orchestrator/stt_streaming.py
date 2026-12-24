"""SSE helpers for partial STT transcripts (MLX-88)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterator

from orchestrator.stt_backends import SttBackend

SSE_MEDIA_TYPE = "text/event-stream"

# Whisper live decoding keeps a 30 s audio window and holds back the last words of each
# chunk until the next one: chunks must be much shorter than the window to keep them.
WHISPER_LIVE_MAX_CHUNK_SECONDS = 5.0

# Voxtral writes 12.5 tokens for each second of sound, silence included, and stops at the end of
# the sound. The limit of the engine (4096) would cut the text of a recording after 5 minutes.
VOXTRAL_MAX_TOKENS = 1_000_000


@dataclass(frozen=True)
class TranscriptionOptions:
    """Options of one transcription, once the server defaults are applied."""

    task: str
    language: str | None
    chunk_duration: float
    word_timestamps: bool = False
    prompt: str | None = None
    temperature: float | None = None
    backend: SttBackend = "whisper"


def encode_sse_event(event: str, payload: dict[str, Any]) -> bytes:
    """Format one Server-Sent Events frame."""
    body = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {body}\n\n".encode("utf-8")


def _qwen3_asr_kwargs(options: TranscriptionOptions, *, stream: bool) -> dict[str, object]:
    given = {
        "language": options.language,
        "system_prompt": options.prompt,
        "temperature": options.temperature,
    }
    return {
        "chunk_duration": options.chunk_duration,
        "stream": stream,
        **{name: value for name, value in given.items() if value not in (None, "")},
    }


def build_generate_kwargs(options: TranscriptionOptions, *, stream: bool) -> dict[str, object]:
    """Build mlx-audio generate() kwargs for the active STT backend."""
    if options.backend == "parakeet":
        return {
            "chunk_duration": options.chunk_duration,
            "stream": stream,
        }
    if options.backend == "qwen3_asr":
        return _qwen3_asr_kwargs(options, stream=stream)
    if options.backend == "voxtral_realtime":
        voxtral_kwargs: dict[str, object] = {"max_tokens": VOXTRAL_MAX_TOKENS, "stream": stream}
        if options.temperature is not None:
            voxtral_kwargs["temperature"] = options.temperature
        return voxtral_kwargs
    if options.backend == "other":
        return {}

    if stream:
        # generate_streaming() has no prompt, temperature or timestamp options.
        live_kwargs: dict[str, object] = {
            "chunk_duration": min(options.chunk_duration, WHISPER_LIVE_MAX_CHUNK_SECONDS),
            "task": options.task,
        }
        if options.language:
            live_kwargs["language"] = options.language
        return live_kwargs

    generate_kwargs: dict[str, object] = {
        "chunk_duration": options.chunk_duration,
        "stream": stream,
        "task": options.task,
        "word_timestamps": options.word_timestamps,
        "return_timestamps": True,
    }
    if options.language:
        generate_kwargs["language"] = options.language
    if options.prompt:
        generate_kwargs["initial_prompt"] = options.prompt
    if options.temperature is not None:
        generate_kwargs["temperature"] = options.temperature
    return generate_kwargs


def _partial_text(chunk: object) -> str:
    if hasattr(chunk, "text"):
        return str(getattr(chunk, "text", "") or "")
    if isinstance(chunk, dict):
        return str(chunk.get("text") or "")
    return str(chunk)


def _chunk_is_final(chunk: object) -> bool:
    if hasattr(chunk, "is_final"):
        return bool(chunk.is_final)
    if isinstance(chunk, dict):
        return bool(chunk.get("is_final") or chunk.get("final"))
    return False


def _iter_chunk_sse(chunks: Any, *, task: str) -> Iterator[bytes]:
    """Yield each chunk's new text as a delta, then the whole text."""
    full_text = ""
    for chunk in chunks:
        text = _partial_text(chunk)
        if not text:
            continue
        full_text += text
        yield encode_sse_event(
            "transcript",
            {
                "object": "stt.transcript.delta",
                "text": text,
                "is_final": _chunk_is_final(chunk),
                "task": task,
            },
        )
    full_text = full_text.strip()
    if full_text:
        yield encode_sse_event(
            "transcript",
            {
                "object": "stt.transcript.completed",
                "text": full_text,
                "is_final": True,
                "task": task,
            },
        )
    yield encode_sse_event("done", {"object": "stt.transcript.done"})


def _resolve_stream_chunks(
    stt_model: object,
    waveform: object,
    *,
    backend: SttBackend,
    generate_kwargs: dict[str, object],
) -> Any | None:
    if backend == "whisper":
        stream_fn = getattr(stt_model, "generate_streaming", None)
        if callable(stream_fn):
            return stream_fn(waveform, **generate_kwargs)
        return None
    if backend in ("parakeet", "qwen3_asr", "voxtral_realtime"):
        return stt_model.generate(waveform, **generate_kwargs)
    return None


def iter_transcription_sse(
    stt_model: object,
    waveform: Any,
    options: TranscriptionOptions,
    *,
    payload_from_result: Any,
) -> Iterator[bytes]:
    """Yield SSE frames with partial and final transcript payloads."""
    stream_chunks = _resolve_stream_chunks(
        stt_model,
        waveform,
        backend=options.backend,
        generate_kwargs=build_generate_kwargs(options, stream=True),
    )
    if stream_chunks is not None:
        yield from _iter_chunk_sse(stream_chunks, task=options.task)
        return

    payload = payload_from_result(
        stt_model.generate(waveform, **build_generate_kwargs(options, stream=False)),
        task=options.task,
    )
    yield encode_sse_event(
        "transcript",
        {
            "object": "stt.transcript.completed",
            "text": payload.get("text", ""),
            "is_final": True,
            "task": options.task,
            "language": payload.get("language"),
            "duration": payload.get("duration"),
            "segments": payload.get("segments") or [],
        },
    )
    yield encode_sse_event("done", {"object": "stt.transcript.done"})
