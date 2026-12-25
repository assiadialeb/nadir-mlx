# Direct examples

These examples call one server on its own port (`11400–11500`), to debug it. For daily use, call the [Nadir Gateway](nadir-gateway.md): the names stay the same when a port changes. The port of a server is in its technical details, on the **Models** page.

## Chat completions (TEXT mode)

```bash
curl http://127.0.0.1:11437/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default_model",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 128
  }'
```

## Embeddings (EMBEDDING mode)

```bash
curl http://127.0.0.1:11438/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default_model",
    "input": ["Local embeddings on Apple Silicon"]
  }'
```

## Rerank (RERANKER mode)

```bash
curl http://127.0.0.1:11439/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is Python?",
    "documents": [
      "Python is a programming language.",
      "The weather is sunny today."
    ],
    "top_n": 2,
    "return_documents": true
  }'
```

## Image generation (IMAGE mode)

```bash
curl http://127.0.0.1:11440/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A luxury food photograph, studio lighting",
    "size": "1024x1024",
    "n": 1,
    "response_format": "b64_json",
    "num_inference_steps": 4
  }'
```

Response images are returned as base64 PNG in `data[].b64_json`. First launch may take 20–30s while mflux loads weights.

## Text-to-speech (TTS mode)

Kokoro requires **`misaki[en]`** for G2P (English + espeak for French, Spanish, etc.). It is included in the Mac app. From source, it is in `requirements.txt`; after upgrading dependencies, **restart the TTS server**.

**Multilingual:** set `lang_code` in the server UI (`f` = French, `a` = American English, …). Default is French (`ff_siwis`).

OpenAI-compatible clients often send voices like `alloy` or `nova`. The TTS server **maps them automatically** to the closest Kokoro voice for the configured language (e.g. `alloy` + French → `ff_siwis`).

For long French texts, split paragraphs with newlines — espeak-based languages truncate very long inputs.

Recommended model: `mlx-community/Kokoro-82M-bf16`.

```bash
curl http://127.0.0.1:11441/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Kokoro-82M-bf16",
    "input": "Hello from Nadir MLX.",
    "voice": "af_heart",
    "speed": 1.0
  }' \
  --output speech.wav
```

List the voices of the model: `GET /v1/audio/voices`.

For Qwen3-TTS, see [Voice and transcription models](voice-models.md).

## Speech-to-text (STT mode)

Supported backends via mlx-audio: **Whisper**, **Parakeet** (e.g. `mlx-community/parakeet-tdt-0.6b-v3`), **Qwen3-ASR** and **Voxtral Mini Realtime** ([compared here](voice-models.md)). Recommended Whisper model: `mlx-community/whisper-large-v3-turbo-asr-fp16`. Legacy `whisper-*-mlx` checkpoints work after Nadir MLX bootstraps tokenizer/processor files from OpenAI. `/v1/audio/translations` remains Whisper-only.

WAV and MP3 uploads are decoded in memory (no temp re-encode). For **M4A / WebM / AAC**, install **ffmpeg** on the host: `brew install ffmpeg`.

```bash
curl http://127.0.0.1:11442/v1/audio/transcriptions \
  -F "file=@sample.wav" \
  -F "model=whisper-large-v3-turbo-asr-fp16" \
  -F "response_format=json"
```
