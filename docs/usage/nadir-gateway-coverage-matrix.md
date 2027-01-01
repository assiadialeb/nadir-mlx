# Nadir Gateway — API coverage matrix

Status of capabilities exposed via the gateway (`:11380/v1`) and gaps vs OpenAI API expectations.

!!! note "Living document"
    Use this page when planning new gateway or upstream features. Update it when acceptance criteria change.

Last updated: December 2026 — no part of an Anthropic or Responses request is dropped silently, stop sequences on every chat server (MLX-190).

## Cross-cutting (all modes)

| Topic | Status |
|-------|--------|
| Alias → RUNNING instance routing | ✅ |
| Aggregated `GET /v1/models` | ✅ |
| `GET /v1/models/{id}` | ✅ |
| Price of the models and cost of each answer | ✅ `pricing` in `/v1/models`, `usage.cost` on the OpenAI APIs: [Prices and budgets](prices-and-budgets.md) |
| In-memory alias cache (avoid DB on every hit) | ✅ (`NADIR_GATEWAY_ROUTE_CACHE_TTL_SECONDS`, default 20s) |
| Wake / idle stop for instances | ✅ [runbook](instance-lifecycle.md) |
| Activity heartbeat + LRU eviction grace | ✅ mid-request `last_used_at` (~15s); grace ≥ `2 ×` heartbeat |
| Global upstream cap + batch share | ✅ `NADIR_GATEWAY_MAX_CONCURRENT_GLOBAL` + `X-Nadir-Priority: batch` / `NADIR_GATEWAY_BATCH_MAX_SHARE` |
| Gateway TTFT / cache telemetry | ✅ `NADIR_GATEWAY_TELEMETRY_*`; Activity page + DB retain; usage-only SSE stripped when client did not opt in |
| Anthropic prompt cache usage fields | ✅ `cache_read_input_tokens`; `input_tokens` = non-cached (JSON + stream `message_delta`) |
| API key auth on gateway | ✅ optional on loopback; required for non-loopback binds via `NADIR_GATEWAY_API_KEY` |
| Trusted Host / Origin guard | ✅ `TrustedHostMiddleware` + reject unknown `Origin`; JSON `Content-Type` required (or absent) |
| Body size limit | ✅ `NADIR_GATEWAY_MAX_BODY_MB` (default 50) |
| Inference worker key forward | ✅ `NADIR_INFERENCE_API_KEY` injected upstream (Nadir workers); mlx-lm/vlm loopback-only |
| `X-Request-Id` on responses | ✅ |
| CORS | ⚠️ opt-in via `NADIR_GATEWAY_CORS_ORIGINS` (no credentials; `*` collapsed safely) |
| Shared upstream httpx client | ✅ |
| `POST /v1/responses` (stateless façade) | ✅ JSON + stream lifecycle events; no `previous_response_id` / store; what is read, refused or ignored: [see below](#openai-responses-part-by-part). A field that asks for nothing (`background: false`, `truncation: "disabled"`, `null`) is accepted |
| `POST /v1/messages` (Anthropic) | ✅ JSON + SSE stream; what is read, refused or ignored: [see below](#anthropic-messages-part-by-part) |
| `POST /v1/messages/count_tokens` | ✅ exact when a Multimodal server runs: the model counts, with its tools and images. ⚠️ Otherwise a guess: 4 characters per token, tools included, 1000 per image. It never starts a model |
| Ollama façade | ✅ `/`, `/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/embed` + legacy `/api/embeddings` |
| Multi-worker uvicorn | ❌ single process by default |
| `/v1/files` (`purpose=batch`) | ✅ streaming upload / list / delete / content; `NADIR_BATCH_FILE_MAX_MB` (default 200) |
| `/v1/batches` (chat JSONL) | ✅ create / get / list / cancel; in the background; incremental `request_counts` + append output/error JSONL |
| Batch retention purge | ✅ terminal jobs + unreferenced blobs after `NADIR_BATCH_RETENTION_DAYS`; shared `input_file_id` safe across jobs |
| Stale `in_progress` after restart | ✅ first worker cycle reconciles to `failed` (fail-closed); CLI `--reconcile-stale` |
| OpenAI Batch parity | ✅ line `id`, `errors` list shape, separate `error_file`; ⏸️ resume/checkpoint, embeddings batch, webhooks, orphan uploads — [ADR 008](https://github.com/assiadialeb/nadir-mlx/blob/main/adr/008-files-batches-spike.md) |

## Anthropic Messages, part by part

A part that Nadir cannot follow gets a **400** whose message starts with the field, for example `messages.0.content.1.source: …`. An option that changes nothing in the answer is accepted, and written once in the gateway log.

| Part of the request | What happens |
|---------------------|--------------|
| Text, tools of the app, `tool_use`, `tool_result` | ✅ `is_error` is told to the model as "The tool failed: …" |
| Images: base64 or web address (http, https) | ✅ on a Multimodal server, in the order of the message. 400 for a `file_id`, and for a Text model that does not read images |
| Images in the result of a tool | ✅ sent in the user message that follows the results: the engines only read images there |
| Documents: plain text, or blocks of text and images | ✅ given as text, between a start mark and an end mark |
| Documents: PDF, `file_id` | ❌ 400. Send the text, or the pages as images |
| `search_result` | ✅ given as text |
| `citations`, `service_tier`, `strict`, `disable_parallel_tool_use` and other unknown options | ⚠️ ignored, written in the log |
| Tools of Anthropic (`web_search_…`, `code_execution_…`, `bash_…`, `computer_…`), `mcp_servers`, `container` | ❌ 400: they do not exist outside Anthropic |
| `temperature`, `top_p`, `top_k` | ✅ |
| `tool_choice` | ✅ sent to the engine: `auto`, `any`, `none`, `tool` |
| `output_config.format` (or `output_format`) | ✅ on a Multimodal server, sent as `response_format` |
| `output_config.effort` | ✅ with `thinking.type: adaptive`, and for the models that have levels |
| `thinking` | ✅ `enabled`, `adaptive` and `disabled`. `display: omitted` hides the reasoning |
| `stop_sequences` | ✅ the answer has `stop_reason: stop_sequence` and the sequence met |
| `max_tokens` reached | ✅ `stop_reason: max_tokens` |

## OpenAI Responses, part by part

The same rule: a **400** with the field in `error.param`, or a line in the gateway log for an option that changes nothing.

| Part of the request | What happens |
|---------------------|--------------|
| Text, images (base64 or web address), audio | ✅ in the order of the message. 400 for a `file_id` |
| `input_file` | ✅ a text file in `file_data`. ❌ 400 for a PDF, a `file_id` or a `file_url` |
| `function_call`, `custom_tool_call` and their results | ✅ images of a result are sent in the user message that follows |
| `reasoning` items | ✅ given back to the model with the call or the answer that follows |
| `item_reference` and other items | ❌ 400: Nadir stores nothing |
| `function` tools | ✅ |
| `custom` tools | ✅ given to the model as a function with one text, `input`; the app receives a `custom_tool_call`. A `grammar` is explained to the model, not imposed |
| `web_search…`, `image_generation` | ⚠️ left out, written in the log, when the request has other tools. 400 when they are alone |
| Other tools of OpenAI (`file_search`, `code_interpreter`, `mcp`, `computer…`, `shell`…) | ❌ 400 |
| `tool_choice` | ✅ `auto`, `none`, `required`, one tool, `allowed_tools` |
| `text.format` | ✅ see [JSON format and choice of a tool](#json-format-and-choice-of-a-tool) |
| `text.verbosity`, `parallel_tool_calls: false`, `include` and other unknown options | ⚠️ ignored, written in the log |
| `max_output_tokens` reached | ✅ `status: incomplete`, reason `max_output_tokens`, event `response.incomplete` |

## JSON format and choice of a tool

The same for the four chat APIs, on Text and Multimodal servers.

| Option | What happens |
|--------|--------------|
| JSON format (`response_format`, `text.format`, `output_config.format`, `format` of Ollama) | ✅ imposed on the answer, token by token. The reasoning stays free, and the model can call a tool instead of answering |
| A schema that cannot be read | ❌ 400 with the reason |
| JSON format with fast generation (MTP) | ✅ this answer is written at the usual speed, the others stay fast |
| JSON format on a Text model with a draft model | ❌ 400 that says what to change |
| JSON format on a Text model whose answers have several parts with marks (gpt-oss) | ❌ 400 |
| `tool_choice: none` | ✅ the model does not see the tools |
| `tool_choice` with one tool | ✅ the model sees this tool only, and is told to call it |
| `tool_choice: required` | ⚠️ the model is told to call a tool. A small model may still answer with text |
| `n` above 1 | ❌ 400: one answer by request |
| `functions`, `function_call`, `modalities` with audio | ❌ 400 with what to use instead |
| `parallel_tool_calls: false`, `prediction`, `service_tier`, `store: true`, `verbosity`, `web_search_options` | ⚠️ ignored, written in the log |

A server started before this version keeps its old behavior until it restarts.

## Stop sequences

mlx-vlm does not read `stop` on its chat endpoint. The gateway then follows the answer itself, cuts it at the first stop sequence and tells the model to stop. This works for the four APIs on a **Multimodal** server, and for `/v1/messages` on a Text server too, to say which sequence was met.

The engine gives its token counts at the end of an answer. For an answer cut this way, `usage` is a guess. `logprobs` with `stop` on a Multimodal server gets a 400.

## TEXT

| Capability | Status |
|------------|--------|
| `POST /v1/chat/completions` | ✅ |
| `POST /v1/completions` (legacy) | ✅ TEXT only |
| **SSE streaming** (`stream: true`) | ✅ gateway + upstream |
| **Tools / function calling** | ⚠️ gateway relay ✅; mlx-lm model-dependent ([matrix](chat-tools-model-matrix.md)) |
| **`response_format` json_object / json_schema** | ✅ imposed, see [JSON format and choice of a tool](#json-format-and-choice-of-a-tool) |
| `logprobs`, `n>1` | ⚠️ mlx-lm limits |
| `/v1/completions` on VLM alias | ❌ 400 (by design) |

**Main gaps:** several answers by request (`n`), a tool call that is really imposed, logprobs with a stop sequence.

## MULTIMODAL (VLM)

| Capability | Status |
|------------|--------|
| Chat + **streaming** via `/v1/chat/completions` | ✅ |
| Multimodal messages (`image_url`: base64 or public web address) | ✅ ([runbook](gateway-runbooks/vlm.md), [matrix](vlm-vision-model-matrix.md)) |
| Multi-image per message | ⚠️ mlx-vlm may keep last image only |
| `/v1/completions` | ❌ 400 |

**Main gap:** multi-image parity upstream; gateway relay is complete.

## EMBEDDING

| Capability | Status |
|------------|--------|
| `POST /v1/embeddings` string + batch | ✅ |
| **Streaming** | ❌ |
| `encoding_format: base64` | ✅ (float32 little-endian) |
| `dimensions` (OpenAI truncation) | ✅ (first N dims) |
| `user`, rate/token limits | ⚠️ partial |

## RERANKER

| Capability | Status |
|------------|--------|
| `POST /v1/rerank` (Jina-like) | ✅ |
| **`model` required** on gateway | ✅ (optional upstream) |
| `return_documents`, `top_n` | ✅ |
| **Streaming** | ❌ |
| Cohere / other API shapes | ❌ |

## IMAGE

| Capability | Status |
|------------|--------|
| `POST /v1/images/generations` | ✅ |
| `b64_json` | ✅ |
| `response_format: url` | ✅ (local gateway URL, no CDN) |
| `GET /v1/images/files/{id}` | ✅ public (unguessable UUID; for `<img src>` without API key) |
| **Streaming** | ❌ |
| edits / variations / inpainting | ⚠️ routes exist; upstream returns **501** Not Implemented |
| Long generation timeout | ⚠️ `NADIR_GATEWAY_PROXY_TIMEOUT_SECONDS` (default 300s) |

## TTS (Kokoro / Qwen3-TTS)

| Capability | Status |
|------------|--------|
| `POST /v1/audio/speech` | ✅ |
| Formats **wav, mp3** | ✅ |
| OpenAI formats **opus, aac, flac, pcm** | ✅ (opus/aac/flac/pcm; ffmpeg required except wav/pcm) |
| **Audio streaming** | ✅ with `stream: true`, Kokoro sends each phrase as it is read (`wav`, `pcm`, `mp3`); the other formats and voices are made whole, then relayed in chunks |
| OpenAI voice → voice of the model | ✅ upstream |
| `speed` | ✅ Kokoro; ignored by Qwen3-TTS |
| `instructions` (GPT-4o mini TTS) | ❌ |

## STT (Whisper / Parakeet / Qwen3-ASR / Voxtral Mini Realtime)

| Capability | Status |
|------------|--------|
| `POST /v1/audio/transcriptions` multipart | ✅ all four |
| `response_format`: json, text, verbose_json, **srt**, **vtt** | ✅ (`srt` and `vtt`: 400 on Voxtral) |
| Input **WAV / MP3** | ✅ |
| **M4A, FLAC, OGG, Opus, WebM** | ✅ with ffmpeg (documented) |
| **Streaming / realtime** | ❌ not supported in v1 (SSE partials: Whisper `generate_streaming` / the others `stream=True`) |
| `/v1/audio/translations` | ✅ Whisper only (400 on the others) |
| Segments + optional `word_timestamps` | ✅ Whisper; Parakeet returns text (+ sentences when available); Qwen3-ASR one segment for each part of the sound; Voxtral text only |
| `prompt` | ✅ Whisper, Qwen3-ASR; ignored for the others |
| `temperature` | ✅ forwarded to mlx-audio; ignored for Parakeet |

## Streaming summary

| Mode | Streaming |
|------|-----------|
| TEXT / VLM chat | ✅ SSE |
| TTS | ✅ chunked binary |
| Embeddings, rerank, image, STT | ❌ |

## Client integration QA priorities

**Ready for integration QA:**

- Chat + stream
- Embeddings batch
- Rerank
- Image `b64_json`
- TTS wav/mp3
- STT multipart WAV

**Likely mismatch points:**

1. STT M4A without ffmpeg on the host
2. Image when client expects a **URL**
3. **`on_demand` cold start** — client `timeout` must be ≥ `NADIR_GATEWAY_WAKE_TIMEOUT_SECONDS` (see [instance-lifecycle.md](instance-lifecycle.md))
4. Rerank / embedding — route must match launch mode (`/v1/rerank`, `/v1/embeddings`)
5. VLM with images — use base64 ([vlm-vision-model-matrix.md](vlm-vision-model-matrix.md))
6. Chat **tools** on models without `tool_parser_type` — see [chat-tools-model-matrix.md](chat-tools-model-matrix.md)

## References

- Integration guide: [nadir-gateway.md](nadir-gateway.md)
- E2E runbooks: see [Nadir Gateway — Per-mode runbooks](nadir-gateway.md#per-mode-runbooks-e2e-validation) (incl. [batch.md](gateway-runbooks/batch.md))
