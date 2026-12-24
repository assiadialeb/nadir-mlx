# Runbook — Gateway STT

Validate `POST /v1/audio/transcriptions` and `POST /v1/audio/translations` (multipart) through Nadir Gateway (`:11380`) for a **RUNNING** STT instance (**Whisper**, **Parakeet**, **Qwen3-ASR** or **Voxtral Mini Realtime**). Translations require Whisper.

## Prerequisites

- Gateway alias with `launch_mode: STT`, e.g. **`whispers`** (Whisper) or **`parakeet`** (Parakeet)
- Instance listening (example port **11445**)
- Sample audio file (WAV recommended)
- **ffmpeg** on the host for M4A / FLAC / OGG / Opus / WebM uploads (`brew install ffmpeg`)

!!! note "Restart gateway"
    Multipart relay requires gateway code that detects Starlette `UploadFile` correctly. After updating Nadir MLX, run `python manage.py run_gateway` again.

!!! tip "Backends"
    All use `POST /v1/audio/transcriptions`. Parakeet ignores `language`, `prompt`, `temperature`, and `word_timestamps`. Qwen3-ASR takes `language`, `prompt` and `temperature`; Voxtral only `temperature`, and has no subtitles. `/v1/audio/translations` returns **400** on all but Whisper.

## 1. Discovery

```bash
curl -s http://127.0.0.1:11380/v1/models | python3 -m json.tool
```

## 2. Create a test WAV (via TTS)

```bash
curl -s -o /tmp/nadir-stt-sample.wav http://127.0.0.1:11380/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "kokoro", "input": "The quick brown fox jumps over the lazy dog", "response_format": "wav"}'
```

## 3. Transcribe via gateway (JSON)

Whisper alias:

```bash
curl -s -w "\nHTTP:%{http_code}\n" http://127.0.0.1:11380/v1/audio/transcriptions \
  -F "file=@/tmp/nadir-stt-sample.wav" \
  -F "model=whispers" \
  -F "response_format=json"
```

Parakeet alias (same route):

```bash
curl -s -w "\nHTTP:%{http_code}\n" http://127.0.0.1:11380/v1/audio/transcriptions \
  -F "file=@/tmp/nadir-stt-sample.wav" \
  -F "model=parakeet" \
  -F "response_format=json"
```

**Expected:** HTTP **200**, JSON `{"text": "…"}` (quality depends on model / audio).

Plain text output:

```bash
curl -s http://127.0.0.1:11380/v1/audio/transcriptions \
  -F "file=@/tmp/nadir-stt-sample.wav" \
  -F "model=whispers" \
  -F "response_format=text"
```

## 4. Subtitles (SRT / VTT)

```bash
curl -s http://127.0.0.1:11380/v1/audio/transcriptions \
  -F "file=@/tmp/nadir-stt-sample.wav" \
  -F "model=whispers" \
  -F "response_format=srt"

curl -s http://127.0.0.1:11380/v1/audio/transcriptions \
  -F "file=@/tmp/nadir-stt-sample.wav" \
  -F "model=whispers" \
  -F "response_format=vtt"
```

Verbose JSON with segment timestamps:

```bash
curl -s http://127.0.0.1:11380/v1/audio/transcriptions \
  -F "file=@/tmp/nadir-stt-sample.wav" \
  -F "model=whispers" \
  -F "response_format=verbose_json"
```

Optional word-level timestamps (**Whisper** / mlx-audio alignment; ignored on Parakeet):

```bash
curl -s http://127.0.0.1:11380/v1/audio/transcriptions \
  -F "file=@/tmp/nadir-stt-sample.wav" \
  -F "model=whispers" \
  -F "response_format=verbose_json" \
  -F "word_timestamps=true"
```

## 5. Translate to English

Whisper `task=translate` via OpenAI-compatible translations route:

```bash
curl -s http://127.0.0.1:11380/v1/audio/translations \
  -F "file=@/tmp/nadir-stt-sample-fr.wav" \
  -F "model=whispers" \
  -F "response_format=json"
```

Output is English text regardless of source language.

On a Parakeet alias, expect HTTP **400** (`Audio translation is only supported for Whisper STT models.`).

## 6. Input formats

| Format | Requirement |
|--------|-------------|
| WAV, MP3 | Works out of the box (miniaudio) |
| M4A, AAC, OGG, Opus, WebM, FLAC | Requires **ffmpeg** on the MLX host |

## 7. Direct upstream (debug)

```bash
curl -s http://127.0.0.1:11445/v1/audio/transcriptions \
  -F "file=@/tmp/nadir-stt-sample.wav" \
  -F "model=whispers" \
  -F "response_format=json"
```

Gateway should return the same shape when routing works.

## 8. Wrong route

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "whispers", "messages": [{"role": "user", "content": "Hi"}]}'
```

**Expected:** HTTP **400**.

## Realtime STT (SSE)

OpenAI Realtime / WebSocket STT is **not supported** in v1. Partial transcripts are available via **Server-Sent Events** on a dedicated route:

```bash
curl -N http://127.0.0.1:11380/v1/audio/transcriptions/stream \
  -F "file=@/tmp/nadir-stt-sample.wav" \
  -F "model=whispers"
```

Parakeet (same stream route; uses mlx-audio `generate(..., stream=True)`):

```bash
curl -N http://127.0.0.1:11380/v1/audio/transcriptions/stream \
  -F "file=@/tmp/nadir-stt-sample.wav" \
  -F "model=parakeet"
```

**Event contract:**

| Event | Payload |
|-------|---------|
| `transcript` | `{"object":"stt.transcript.delta\|completed","text":"…","is_final":false\|true,"task":"transcribe"}` |
| `done` | `{"object":"stt.transcript.done"}` |
| `error` | `{"object":"stt.transcript.error","message":"…"}` |

A `delta` event contains only the **new** text since the previous one, spaces included: join them to follow the transcript. The `completed` event contains the whole text.

Whisper uses `generate_streaming` when available; Parakeet, Qwen3-ASR and Voxtral use `generate(stream=True)`. Otherwise the server emits one completed transcript after batch `generate()`.

Multipart fields shared on the stream route: `language`, `chunk_duration`, `word_timestamps`, `prompt`, `temperature`. Live transcription ignores some of them: Whisper applies `language` and `chunk_duration` (5 seconds at most, so that no word is lost between chunks); Parakeet only applies `chunk_duration`; Qwen3-ASR applies `language`, `chunk_duration`, `prompt` and `temperature`; Voxtral only `temperature`. `response_format` is ignored on the stream route (JSON-shaped events only).

Direct upstream:

```bash
curl -N http://127.0.0.1:11445/v1/audio/transcriptions/stream \
  -F "file=@/tmp/nadir-stt-sample.wav" \
  -F "model=whispers"
```

## Batch-only note

For SRT/VTT/plain text, keep using `POST /v1/audio/transcriptions` (non-stream).

## Troubleshooting

| HTTP | Cause | Action |
|------|--------|--------|
| 422 on `file` | Old gateway multipart bug | Restart gateway with latest code |
| 400 | Empty file | Check `-F file=@path` |
| 400 | Unsupported `response_format` | Use `json`, `text`, `verbose_json`, `srt`, or `vtt` |
| 400 | ffmpeg missing | Install ffmpeg or upload WAV/MP3 |
| 400 | translations on a model other than Whisper | Use a Whisper STT alias |
| 400 | `srt` or `vtt` on Voxtral | Use another STT alias |
| 503 | STT not running | Start instance in UI |
