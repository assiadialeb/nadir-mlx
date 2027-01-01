# Server configuration reference

Reference for Nadir inference instance `server_config`: standard form fields, lifecycle (`ops`), and the **Advanced (JSON)** block (**All settings (JSON)** on the Models page).

!!! note "Living document"
    Keys and wiring follow `orchestrator/server_config_schema.py` and `orchestrator/server_manager.py`. Update this page when the whitelist or launch commands change.

Last updated: December 2026 (settings recommended by the author of the model).

## Where to configure

1. Open **Models** in the Nadir UI and select a model.
2. Click **Options…**.
3. Standard fields render as form inputs; expert flags go in **All settings (JSON)**.
4. Choose **Save and Restart** (or **Save and Start**) — flags are passed at process launch only.

The UI shows the allowed keys for the selected launch mode under the JSON field.

## `server_config` shape

Stored on each `InferenceInstance` as JSON:

```json
{
  "host": "127.0.0.1",
  "model_id": "gemma-4-e2b",
  "trust_remote_code": false,
  "advanced": {},
  "ops": {
    "lifecycle_mode": "always_on",
    "idle_minutes": 30,
    "auto_restart": false,
    "auto_restart_max_retries": 3
  }
}
```

| Section | Edited in UI | Purpose |
|---------|--------------|---------|
| Top-level fields (`host`, `model_id`, …) | Form inputs | Defaults for every request on this instance |
| `advanced` | Advanced (JSON) textarea | Backend-specific flags → MLX CLI arguments |
| `ops` | Lifecycle / auto-restart fields | Wake, idle offload, health recovery (not forwarded to mlx-lm / mlx-vlm) |

Unknown keys inside `advanced` are **rejected** at save time for the selected launch mode.

---

## Advanced key wiring status

All whitelisted `advanced` keys are forwarded at instance **Start** via `server_manager._build_launch_command` → mode-specific launcher → MLX backend process.

| Launch mode | Allowed keys | Wired |
|-------------|--------------|-------|
| TEXT | `adapter_path`, `draft_model`, `num_draft_tokens`, `chat_template_args`, `temp`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `prompt_cache_size`, `prompt_cache_bytes`, `decode_concurrency`, `prompt_concurrency`, `prefill_step_size`, plus `kv_bits` / `kv_quant_scheme` / `kv_group_size` when mlx-lm exposes `--kv-bits` | Yes → `mlx_lm.server` CLI |
| MULTIMODAL | `adapter_path`, `draft_model`, `draft_kind`, `draft_block_size`, `kv_bits`, `kv_quant_scheme`, `kv_group_size`, `enable_thinking`, `thinking_budget`, `prompt_cache_bytes`, `temp`, `top_p`, `top_k`, `repetition_penalty` | Yes → `mlx_vlm.server` CLI |
| IMAGE | `quantize_override` | Yes → `image_server` (`apply_quantize_override`) |
| TTS | `response_format` | Yes → `tts_server` default codec |
| TTS | `voices_path` | Yes → voices of `tts_server` |
| EMBEDDING, RERANKER, STT | — | No advanced keys (empty `{}` only) |

Source of truth: `orchestrator/server_config_schema.py` (`ADVANCED_WHITELIST`) and `orchestrator/server_manager.py`.

---

## Standard form fields (not in Advanced JSON)

These are **not** part of `advanced`; use the main form.

### All launch modes

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `host` | `127.0.0.1` \| `0.0.0.0` | `127.0.0.1` | Bind address. **Prefer `127.0.0.1`** and expose clients only through the Nadir gateway. `0.0.0.0` makes the inference port reachable on the LAN; mlx-lm / mlx-vlm have **no auth**. Migration `0015` rebinds existing `0.0.0.0` rows to `127.0.0.1`; the Models page flags any non-loopback host with a warning sign and a **LAN-exposed · no key** note. |
| `model_id` | string | model folder name | **Gateway alias** — value clients send in the OpenAI `model` field (TEXT instances are rewritten to `default_model` upstream). |

### Specialized models

`specialized` is a list, for chat models only: `name`, `system_prompt`, `temperature`, `max_tokens`, `reasoning` (`off`, `on`, or `low`, `high`, `max` for the models that always think), `summarize` (`true` to summarize long conversations). It has its own window, not the form. Only the gateway reads it. See [Specialized models](specialized-models.md).

`protection` is the list of the [protection rules](protection-rules.md) of the model: `personal`, `secrets`, `words`, `size`, and a name such as `own-1a2b3c` for each rule that you added. Each specialized model has its own. It is set on the **Protection** page, not in the form.

`summarize` (`false` by default, chat models only) is the option **Summarize long conversations** of the model itself. Only the gateway reads it. See [Long conversations](nadir-gateway.md#long-conversations).

### TEXT & MULTIMODAL

| Field | Type | Description |
|-------|------|-------------|
| `max_tokens` | int (1–131072) | Longest answer when the client omits `max_tokens`. Empty: chosen for this model and this Mac, see [Who chooses](#who-chooses-the-settings-of-the-answers). |
| `temp`, `top_p`, `top_k`, `repetition_penalty` | number | **Style of the answers**, when the client does not say. Stored in `advanced`. Empty: the author of the model, then the engine. |
| `trust_remote_code` | bool | Pass `--trust-remote-code` to mlx-lm / mlx-vlm. **WARNING:** executes Python from the Hugging Face repo (custom tokenizers / architectures). Enable only for models you trust. Without it, no model runs a Python file of its folder, whatever its kind. |
| `enable_thinking` | bool (Off / On) | **Reasoning.** What the model does when the app does not say. **MULTIMODAL:** stored as `advanced.enable_thinking`. **TEXT:** stored as `advanced.chat_template_args.enable_thinking`. Default: off. Disable for report-style clients (e.g. Spectra). |

### Who chooses the settings of the answers

For `temp`, `top_p`, `top_k` and `repetition_penalty`, the first one that says something wins:

1. the app, in its request;
2. the options of the server;
3. the author of the model, in its `generation_config.json`;
4. the engine.

The options show the value used when a field is empty, and who chose it. `do_sample: false` in the file of the author means a temperature of 0. Values that are not valid are ignored.

`max_tokens` follows the same order, but its default is computed at each start: 8192, 4096, 2048 or 1024 tokens. It is the largest size that takes at most one eighth of the memory left by the model, and at most half of the longest conversation of the model. When `max_kv_size` is set, it is also at most a quarter of it.

A server that already has a value keeps it. Servers created before this change often have `max_tokens` 512 and, for Gemma, `max_kv_size` 8192: empty these fields to use the new defaults.

### MULTIMODAL only

| Field | Type | Description |
|-------|------|-------------|
| `max_kv_size` | int (512–1000000) | `--max-kv-size` — caps KV cache size in tokens. Empty: no limit but the one of the model. With a limit, mlx-vlm refuses a question that does not fit in it together with the longest answer. |
| `reasoning_effort` | `low` \| `high` \| `max` | **Reasoning.** Only for the models that always think (Mistral 5), in place of `enable_thinking`. Applied by the gateway to the requests that do not ask for a level. Default: empty, the model uses `high`. See [Models that always think](nadir-gateway.md#models-that-always-think). |
| `thinking_budget` | int (1–32768) | **Longest reasoning (tokens).** Then the model must answer. Stored in `advanced`. Keep it well below the longest answer, which counts both. It also applies to the [specialized models](specialized-models.md) that turn the reasoning on, even when it is off here. Empty: no limit. Not shown for the models that always think. |
| `source_language`, `target_language` | language code | **Translate from**, **Translate into.** Only for a [translation model](translation-models.md), when the request does not say. Its other chat options are not shown: the style of the answers, the reasoning, the summaries and `prompt_cache`. |
| `prompt_cache` | bool (checkbox) | **Remember the start of conversations.** Default: on. In memory only. See [Prompt cache](nadir-gateway.md#prompt-cache-prefix-kv-ttft). |

### RERANKER

| Field | Type | Description |
|-------|------|-------------|
| `disable_batching` | bool | `--disable-batching` for local-reranker debugging. |

### IMAGE

| Field | Type | Description |
|-------|------|-------------|
| `default_quality` | `fast` \| `balanced` \| `quality` | Default when the API omits `quality`. |

### TTS

| Field | Type | Description |
|-------|------|-------------|
| `voice_id` | string | Default voice when the client omits `voice`. The choices are the voices of the model. |
| `voice_description` | string | Only for [Qwen3-TTS VoiceDesign](voice-models.md#qwen3-tts-voicedesign), in place of `voice_id`: the voice to use when the client omits `instructions`. |
| `speaking_rate` | float (0.25–4.0) | Speed multiplier, by steps of 0.05 in the UI. Kokoro only. |
| `lang_code` | string | Kokoro: phonetic language code (e.g. `a`, `f`). Qwen3-TTS: name of the language (e.g. `french`), or `auto`. |

### STT

| Field | Type | Description |
|-------|------|-------------|
| `language` | string | ISO code (`en`, `fr`, …). Empty = auto-detect (Whisper and Qwen3-ASR; ignored by Parakeet). |
| `chunk_duration` | float (1–120) | Audio window in seconds, by steps of 0.5 in the UI. |

Voxtral Mini Realtime has neither option. A voice or transcription model of [another family](voice-models.md#other-families) has none of the options above.

### Lifecycle (`ops`)

| Field | Values | Description |
|-------|--------|-------------|
| `lifecycle_mode` | `always_on` \| `on_demand` \| `manual` | `on_demand` stops after idle and wakes on request; `manual` never auto-starts or wakes (UI only). |
| `idle_minutes` | 5–1440 | **Per-instance** idle threshold when `lifecycle_mode` is `on_demand`. |
| `pinned` | bool | Never selected for memory-pressure LRU eviction (idle offload still applies when on demand). |
| `warmup_on_load` | bool | After start/wake, run a 1-token generation so Metal compile is paid before the first user request (default `true`). |
| `speculative_wake` | bool | Background wake on `GET /v1/models/{id}` or Ollama `/api/show` when stopped and on demand. |
| `auto_restart` | bool | Start an always-on model again when its engine ended. Nadir sees it in about 2 seconds. |
| `auto_restart_max_retries` | 1–20 | Tries after a failure, then the model stays stopped until you start it. A model that worked for one hour gets all its tries again. |

See [instance-lifecycle.md](instance-lifecycle.md) for gateway wake behaviour.

---

## Advanced JSON — TEXT (`mlx-lm`)

Allowed keys: `adapter_path`, `draft_model`, `num_draft_tokens`, `chat_template_args`, `temp`, `top_p`, `top_k`, `min_p`, `prompt_cache_size`, `prompt_cache_bytes`, `decode_concurrency`, `prompt_concurrency`.

Each key maps to a `--kebab-case` CLI flag on `mlx_lm.server` at instance start.

| Key | CLI flag | Type | Description |
|-----|----------|------|-------------|
| `adapter_path` | `--adapter-path` | string | Path to LoRA / adapter weights. |
| `draft_model` | `--draft-model` | string | Speculative decoding draft model path or HF id. |
| `num_draft_tokens` | `--num-draft-tokens` | int | Draft tokens per speculative step. |
| `chat_template_args` | `--chat-template-args` | object | JSON object passed to the tokenizer `apply_chat_template` (serialized as JSON string). Use for template toggles, e.g. `{"enable_thinking": false}` on thinking-capable text models. |
| `temp` | `--temp` | float | Default sampling temperature (0 to 2). |
| `top_p` | `--top-p` | float | Nucleus sampling (default 1.0). |
| `top_k` | `--top-k` | int | Top-k sampling (0 = disabled). |
| `min_p` | `--min-p` | float | Min-p sampling (0 = disabled). |
| `repetition_penalty` | applied by Nadir | float (0.5–2) | 1 does nothing. A little more than 1 avoids repeated words. |
| `prompt_cache_size` | `--prompt-cache-size` | int (1–128) | Max distinct prefix KV caches in the mlx-lm LRU. New TEXT configs default from host unified memory (10–32). |
| `prompt_cache_bytes` | `--prompt-cache-bytes` | int (≥1e6) | Optional hard byte budget. **Omitted by default** (mlx-lm unlimited) so a large agent prefix is not immediately LRU-evicted. Set explicitly only when you want a cap. |
| `decode_concurrency` | `--decode-concurrency` | int (1–256) | Requests decoded in one batch (mlx-lm default 32). Also caps the gateway per-instance slots so excess requests queue in the gateway, where interactive traffic is served first. Each concurrent request holds its own KV cache: lower it for long contexts on 32–48 GB Macs. |
| `prompt_concurrency` | `--prompt-concurrency` | int (1–64) | Prompts prefilled in one batch (mlx-lm default 8). Lower it when long agent prompts arrive together and TTFT spikes. |

!!! tip "Reasoning of TEXT models"
    **Reasoning**, in the options, writes `chat_template_args.enable_thinking`. In the JSON, there is **no** `enable_thinking` key for TEXT. Use `chat_template_args` when the mlx-lm chat template supports it, or rely on model-native thinking tokens in the stream (`delta.reasoning`).

!!! tip "Prompt cache for agents"
    Multi-turn agents that reuse the same system prompt + tools across turns get lower TTFT when the shared prefix hits the mlx-lm prompt cache. Keep tool **order** stable client-side; Nadir façades canonicalize JSON object key order so Anthropic / OpenAI / Responses / Ollama do not silently break prefix equality. Hit rate is shown on the Activity page (cached / prompt tokens from MLX-123 telemetry).

**Example — Qwen with adapter and sampling:**

```json
{
  "adapter_path": "/path/to/lora",
  "temp": 0.7,
  "top_p": 0.9,
  "top_k": 40
}
```

**Example — disable thinking in chat template:**

```json
{
  "chat_template_args": {
    "enable_thinking": false
  }
}
```

**Example — raise prompt-cache capacity on a 48 GB Mac:**

```json
{
  "prompt_cache_size": 24,
  "prompt_cache_bytes": 2147483648
}
```

---

## Advanced JSON — MULTIMODAL (`mlx-vlm`) {#advanced-json-multimodal-mlx-vlm}

Allowed keys: `adapter_path`, `draft_model`, `draft_kind`, `draft_block_size`, `kv_bits`, `kv_quant_scheme`, `kv_group_size`, `enable_thinking`, `thinking_budget`, `prompt_cache_bytes`, `temp`, `top_p`, `top_k`, `repetition_penalty`.

| Key | CLI flag | Type | Description |
|-----|----------|------|-------------|
| `adapter_path` | `--adapter-path` | string | Adapter weights for the VLM. |
| `draft_model` | `--draft-model` | string | Speculative drafter (e.g. DFlash, Gemma assistant). |
| `draft_kind` | `--draft-kind` | `dflash` \| `eagle3` \| `mtp` | Drafter family; auto-detected if omitted. |
| `draft_block_size` | `--draft-block-size` | int | Set the number of tokens of a block (the guesses, plus one). Without it, fast generation (MTP) chooses it from the text. |
| `kv_bits` | `--kv-bits` | number | KV cache quantization bit width (e.g. `3.5` for TurboQuant). |
| `kv_quant_scheme` | `--kv-quant-scheme` | `uniform` \| `turboquant` | KV quantization backend. |
| `kv_group_size` | `--kv-group-size` | int | Group size for uniform KV quant. |
| `enable_thinking` | `--enable-thinking` | bool | Default thinking mode when the client does not set `enable_thinking`. Streams reasoning in `delta.reasoning`. |
| `thinking_budget` | `--thinking-budget` | int | Max tokens inside a thinking block: then the model must answer. Keep it well below the longest answer, that counts both. |
| `prompt_cache_bytes` | launcher setting | int (≥1e6) | Memory limit of the prompt cache. Default: 1/8 of the Mac, between 1 and 8 GiB. |
| `temp`, `top_p`, `top_k`, `repetition_penalty` | applied by Nadir | number | See [Who chooses](#who-chooses-the-settings-of-the-answers). |

!!! warning "Agents and streaming clients"
    With `enable_thinking: true`, most output may land in `reasoning` instead of `content`. Ensure your client aggregates `reasoning` / `reasoning_content`, not only `content`.

**Example — Gemma 4 VLM with thinking:**

```json
{
  "enable_thinking": true,
  "thinking_budget": 3072
}
```

Without this limit, Gemma 4 can check its answer again and again, and stop before it writes it.

**Example — Gemma 4 MTP (E4B / E2B, bf16 assistant only):**

```json
{
  "draft_model": "/path/to/models/gemma-4-E4B-it-assistant-bf16",
  "draft_kind": "mtp",
  "draft_block_size": 6
}
```

!!! warning "MTP + quantized assistants"
    For E2B/E4B assistants with `use_ordered_embeddings`, mlx-vlm 0.6.x MTP requires an **unquantized** drafter (`*-assistant-bf16`). Pairing a QAT/4bit target with a QAT/4bit assistant (e.g. `gemma-4-E4B-it-qat-assistant-4bit`) loads successfully but **crashes at first generation** with a `MaskedEmbedder` reshape error. Keep the target quantized if needed; only the `draft_model` must be bf16.

    See [Gemma 4 MTP runbook](gateway-runbooks/gemma4-mtp.md) and the [compatibility matrix](draft-mtp-compatibility-matrix.md).

**Example — KV quant for long context:**

```json
{
  "kv_bits": 4,
  "kv_quant_scheme": "uniform",
  "kv_group_size": 64
}
```

---

## Advanced JSON — IMAGE

Allowed keys: `quantize_override`, `loras`.

| Key | Type | Description |
|-----|------|-------------|
| `quantize_override` | int | Override mflux quantize bits when auto-detection from the folder name is wrong. Passed to the image server at launch (`image_model_profiles.apply_quantize_override`). |
| `loras` | list | [LoRA files](gateway-runbooks/image.md#loras) of the models folder, each with its strength. Only the page of this Mac can change it: not an app, an assistant (MCP) or another Mac. |

!!! tip "When to use"
    Quantization is inferred from the model folder name by default (`image_model_profiles.py`). Set `quantize_override` when the folder name does not reflect the checkpoint bit width (e.g. renamed local copy).

---

## Advanced JSON — TTS

Allowed keys: `response_format`, `voices_path`.

| Key | Type | Description |
|-----|------|-------------|
| `response_format` | string | Default audio codec for `POST /v1/audio/speech` when the client omits the field (`wav`, `mp3`, `opus`, `aac`, `flac`, `pcm`). Passed at TTS server launch. |
| `voices_path` | string | Folder of [your own voices](voice-models.md#your-own-voices), in the models folder. Only the page of this Mac can change it: not an app, an assistant (MCP) or another Mac. |

!!! tip "Per-request override"
    Clients can still send `response_format` on each speech request; `advanced.response_format` only sets the instance default.

---

## Advanced JSON — EMBEDDING, RERANKER, STT

No advanced keys are whitelisted. Use an empty object `{}` or omit `advanced`.

---

## Validation rules

- `advanced` must be a JSON **object** (not an array or string).
- Keys must match the whitelist for the instance `launch_mode`.
- `null` values are stripped on save.
- Boolean `true` for flags like `enable_thinking` becomes `--enable-thinking` with no value.
- Object values (e.g. `chat_template_args`) are JSON-serialized into a single CLI argument.

## Restart checklist

1. Edit configuration → Save.
2. **Stop** the instance (wait until status is `STOPPED`).
3. **Start** again.
4. Confirm **Running** and probe via gateway: `GET /v1/models` or a smoke `POST /v1/chat/completions`.

On-demand instances that were offloaded wake on the next gateway request with the updated config.

## Related docs

- [instance-lifecycle.md](instance-lifecycle.md) — wake, idle offload, `ops` fields
- [chat-tools-model-matrix.md](chat-tools-model-matrix.md) — tools / structured output per model family
- [vlm-vision-model-matrix.md](vlm-vision-model-matrix.md) — vision inputs for MULTIMODAL
- [nadir-gateway.md](nadir-gateway.md) — gateway aliases and client setup

## Source of truth (code)

| File | Role |
|------|------|
| `orchestrator/server_config_schema.py` | Field specs, `ADVANCED_WHITELIST`, validation |
| `orchestrator/server_manager.py` | `_build_launch_command`, CLI mapping |
| `orchestrator/static/orchestrator/js/models.js` | Options form, JSON field and allowed-keys hint |
