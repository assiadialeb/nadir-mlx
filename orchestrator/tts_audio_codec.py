"""TTS response format normalization and audio encoding helpers."""

from __future__ import annotations

import io
import shutil
import struct
import subprocess
from collections.abc import Iterable, Iterator
from threading import Thread
from typing import Final

import numpy as np

SUPPORTED_TTS_RESPONSE_FORMATS: Final[frozenset[str]] = frozenset({
    "wav",
    "mp3",
    "opus",
    "aac",
    "flac",
    "pcm",
})

TTS_RESPONSE_MEDIA_TYPES: Final[dict[str, str]] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "pcm": "audio/L16",
}


# The formats that can leave before the end of the text is read.
STREAMED_FORMATS: Final[frozenset[str]] = frozenset({"wav", "pcm", "mp3"})


class TtsFormatError(ValueError):
    """Raised when the client requests an unsupported TTS response format."""

    def __init__(self, response_format: str) -> None:
        self.response_format = response_format
        supported = ", ".join(sorted(SUPPORTED_TTS_RESPONSE_FORMATS))
        super().__init__(
            f"Unsupported response_format '{response_format}'. "
            f"Supported formats: {supported}."
        )


def normalize_tts_response_format(raw: str | None) -> str:
    """Normalize and validate an OpenAI-style TTS response_format value."""
    normalized = (raw or "wav").strip().lower()
    if normalized not in SUPPORTED_TTS_RESPONSE_FORMATS:
        raise TtsFormatError(normalized)
    return normalized


def resolve_tts_response_format(
    request_format: str | None,
    server_default: str | None,
) -> str:
    """Pick request format when set, otherwise server_config advanced default."""
    return normalize_tts_response_format(request_format or server_default)


def tts_media_type(response_format: str) -> str:
    """Return the HTTP media type for a TTS response format."""
    return TTS_RESPONSE_MEDIA_TYPES[normalize_tts_response_format(response_format)]


def _audio_to_int16_mono(audio: np.ndarray) -> tuple[np.ndarray, int]:
    """Convert synthesized audio to mono int16 samples."""
    samples = np.asarray(audio)
    if samples.dtype in (np.float32, np.float64):
        samples = np.clip(samples, -1.0, 1.0)
        samples = (samples * 32767).astype(np.int16)
    elif samples.dtype != np.int16:
        samples = samples.astype(np.int16)

    if samples.ndim > 1:
        samples = samples.mean(axis=1).astype(np.int16)
    return samples, 1


def _ffmpeg(kind: str) -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError(f"ffmpeg is required for {kind} encoding. Install with: brew install ffmpeg")
    return path


def _encode_aac_with_ffmpeg(
    buffer: io.BytesIO,
    audio: np.ndarray,
    sample_rate: int,
) -> None:
    ffmpeg_path = _ffmpeg("AAC")
    samples, nchannels = _audio_to_int16_mono(audio)
    pcm_bytes = samples.tobytes()
    command = [
        ffmpeg_path,
        "-y",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(nchannels),
        "-i",
        "pipe:0",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-f",
        "adts",
        "pipe:1",
    ]
    result = subprocess.run(command, input=pcm_bytes, capture_output=True, check=False)
    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace")
        raise RuntimeError(f"ffmpeg AAC encoding failed: {stderr}")
    buffer.write(result.stdout)
    buffer.seek(0)


def encode_speech_audio(
    audio: np.ndarray,
    sample_rate: int,
    response_format: str,
) -> tuple[bytes, str]:
    """Encode synthesized speech audio for an OpenAI-compatible response."""
    normalized = normalize_tts_response_format(response_format)
    buffer = io.BytesIO()

    if normalized == "aac":
        _encode_aac_with_ffmpeg(buffer, audio, sample_rate)
    else:
        from mlx_audio.audio_io import write as audio_write

        audio_write(buffer, audio, sample_rate, format=normalized)

    return buffer.getvalue(), tts_media_type(normalized)


def _wav_header(sample_rate: int) -> bytes:
    """The start of a WAV file whose length is not known yet: mono, 16 bits."""
    unknown = 0xFFFFFFFF
    kind = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
    return struct.pack("<4sI4s", b"RIFF", unknown, b"WAVE") + kind + struct.pack("<4sI", b"data", unknown)


def stream_speech_audio(sounds: Iterable[np.ndarray], sample_rate: int, response_format: str) -> Iterator[bytes]:
    """The bytes of each sound as soon as it is made, for one of ``STREAMED_FORMATS``.

    Raises:
        RuntimeError: before any byte, when ffmpeg is missing.
    """
    pieces = (_audio_to_int16_mono(sound)[0].tobytes() for sound in sounds)
    if response_format == "mp3":
        return _stream_mp3(pieces, sample_rate, _ffmpeg("MP3"))
    return _with_header(_wav_header(sample_rate) if response_format == "wav" else b"", pieces)


def _with_header(header: bytes, pieces: Iterator[bytes]) -> Iterator[bytes]:
    if header:
        yield header
    yield from pieces


def _stream_mp3(pieces: Iterator[bytes], sample_rate: int, ffmpeg_path: str) -> Iterator[bytes]:
    source = ["-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0"]
    command = [ffmpeg_path, "-v", "error", *source, "-b:a", "128k", "-flush_packets", "1", "-f", "mp3", "pipe:1"]
    failures: list[Exception] = []
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as encoder:

        def feed() -> None:
            try:
                with encoder.stdin:
                    for piece in pieces:
                        encoder.stdin.write(piece)
                        encoder.stdin.flush()
            except Exception as error:
                failures.append(error)

        feeder = Thread(target=feed, name="mp3-feeder", daemon=True)
        feeder.start()
        try:
            while chunk := encoder.stdout.read1():
                yield chunk
        finally:
            # The app can leave before the end: the encoder stops, then the voice after its phrase.
            encoder.kill()
            feeder.join()
    if failures:
        raise failures[0]


def iter_encoded_audio_chunks(
    encoded_audio: bytes,
    chunk_size: int = 8192,
) -> Iterator[bytes]:
    """Yield fixed-size chunks from encoded audio for streaming responses."""
    for offset in range(0, len(encoded_audio), chunk_size):
        yield encoded_audio[offset : offset + chunk_size]
