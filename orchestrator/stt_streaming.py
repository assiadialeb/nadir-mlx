"""SSE helpers for partial STT transcripts (MLX-88)."""

from __future__ import annotations

import json
from typing import Any, Iterator

from orchestrator.stt_backends import SttBackend

SSE_MEDIA_TYPE = "text/event-stream"

# Whisper live decoding keeps a 30 s audio window and holds back the last words of each
# chunk until the next one: chunks must be much shorter than the window to keep them.
WHISPER_LIVE_MAX_CHUNK_SECONDS = 5.0


def encode_sse_event(event: str, payload: dict[str, Any]) -> bytes:
    """Format one Server-Sent Events frame."""
    body = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {body}\n\n".encode("utf-8")


def build_generate_kwargs(
    *,
    task: str,
    effective_language: str | None,
    effective_chunk: float,
    word_timestamps: bool,
    prompt: str | None,
    temperature: float | None,
    stream: bool,
    backend: SttBackend = "whisper",
) -> dict[str, object]:
    """Build mlx-audio generate() kwargs for the active STT backend."""
    if backend == "parakeet":
        return {
            "chunk_duration": effective_chunk,
            "stream": stream,
        }

    if stream:
        # generate_streaming() has no prompt, temperature or timestamp options.
        live_kwargs: dict[str, object] = {
            "chunk_duration": min(effective_chunk, WHISPER_LIVE_MAX_CHUNK_SECONDS),
            "task": task,
        }
        if effective_language:
            live_kwargs["language"] = effective_language
        return live_kwargs

    generate_kwargs: dict[str, object] = {
        "chunk_duration": effective_chunk,
        "stream": stream,
        "task": task,
        "word_timestamps": word_timestamps,
        "return_timestamps": True,
    }
    if effective_language:
        generate_kwargs["language"] = effective_language
    if prompt:
        generate_kwargs["initial_prompt"] = prompt
    if temperature is not None:
        generate_kwargs["temperature"] = temperature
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
    if backend == "parakeet":
        return stt_model.generate(waveform, **generate_kwargs)
    return None


def iter_transcription_sse(
    stt_model: object,
    waveform: Any,
    *,
    task: str,
    effective_language: str | None,
    effective_chunk: float,
    word_timestamps: bool,
    prompt: str | None,
    temperature: float | None,
    payload_from_result: Any,
    backend: SttBackend = "whisper",
) -> Iterator[bytes]:
    """Yield SSE frames with partial and final transcript payloads."""
    generate_kwargs = build_generate_kwargs(
        task=task,
        effective_language=effective_language,
        effective_chunk=effective_chunk,
        word_timestamps=word_timestamps,
        prompt=prompt,
        temperature=temperature,
        stream=True,
        backend=backend,
    )

    stream_chunks = _resolve_stream_chunks(
        stt_model,
        waveform,
        backend=backend,
        generate_kwargs=generate_kwargs,
    )
    if stream_chunks is not None:
        yield from _iter_chunk_sse(stream_chunks, task=task)
        return

    payload = payload_from_result(
        stt_model.generate(
            waveform,
            **build_generate_kwargs(
                task=task,
                effective_language=effective_language,
                effective_chunk=effective_chunk,
                word_timestamps=word_timestamps,
                prompt=prompt,
                temperature=temperature,
                stream=False,
                backend=backend,
            ),
        ),
        task=task,
    )
    yield encode_sse_event(
        "transcript",
        {
            "object": "stt.transcript.completed",
            "text": payload.get("text", ""),
            "is_final": True,
            "task": task,
            "language": payload.get("language"),
            "duration": payload.get("duration"),
            "segments": payload.get("segments") or [],
        },
    )
    yield encode_sse_event("done", {"object": "stt.transcript.done"})
