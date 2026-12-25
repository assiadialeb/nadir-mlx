# Integration recipes

Settings to copy, to use your models from other apps.

## The “Connect an app” window

Nadir writes the settings for you. Open **Models**, select a chat model, then click **Connect an App…**. Each specialized name has its own **Connect…** button.

1. Choose the app.
2. Say where it runs. The address follows.
3. Copy the settings, and paste them where the window says.

Nadir only shows the settings. It never writes in the files of your apps.

| Where the app runs | Address |
|---|---|
| On this Mac | `http://127.0.0.1:11380` |
| In Docker on this Mac | `http://host.docker.internal:11380` (tried with Docker Desktop). Nadir does not need to be open to the network |
| On another computer | One of the **Addresses of this Mac**, in Settings. Nadir must answer the **Devices on my network** |
| Through another address | The one you type, for example the proxy of your company. It is not saved |

**The key** is never in the window. When Nadir has a key, the settings contain `YOUR-NADIR-KEY`: replace it with the key from **Settings**, **Key for your apps**. Without a key, they contain `no-key`: keep it, because some apps refuse an empty key.

**For a colleague**, choose **On another computer**, then **Copy for a Colleague**. The text has the address, the model and where to paste. Send the key separately. The address starts with `http`: nothing is encrypted, so use a network that you trust.

**The window warns you**, and never blocks you, when:

- a coding app gets a model that cannot use tools;
- a coding app gets a model that reads less than 32,000 tokens;
- the model is asleep (the first answer takes longer) or off.

!!! tip "A proxy in front of Nadir"
    If requests fail with `Invalid host header`, the proxy passes its own name on to Nadir. Add this name to **Addresses of this Mac**.

## What was tried

Each app of the window answered through Nadir on 24 December 2026, unless another date is given, with the settings below and a small model (Qwen3-VL-4B). A larger model does better work in a coding app.

| App | Version | What was tried | From |
|---|---|---|---|
| OpenCode | 2.6.7 | Read and create a file | This Mac, and another computer (`http`) |
| Cline | 4.1.30, in VS Code 1.151.1 | Read and create a file | This Mac |
| Continue | 2.0.0, in VS Code 1.151.1 | Read a file and propose a change | This Mac |
| Zed | 1.33.0, on 25 December 2026 | Read, change and create a file | This Mac |
| Claude Code | 2.1.352 | Read, change and create a file | This Mac, and another computer (`http`) |
| Open WebUI | 0.14.3, official Docker image | A chat | Docker on this Mac |
| Other | `curl` | One question to each of the three addresses | This Mac |

The “other computer” was a virtual Mac on this Mac, where OpenCode and Claude Code created a file. The examples below are for a model named `qwen-code`, on this Mac, with a key.

---

## OpenCode

Paste this in the file `~/.config/opencode/opencode.json` of your home folder. If the file already has content, keep it and add only the `nadir` part, inside `providers`. Then start OpenCode again, and choose the model with `/models`.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "nadir/qwen-code",
  "providers": {
    "nadir": {
      "name": "Nadir",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:11380/v1",
        "apiKey": "YOUR-NADIR-KEY"
      },
      "models": {
        "qwen-code": {
          "name": "qwen-code",
          "capabilities": {
            "tools": true,
            "input": [
              "text",
              "image"
            ],
            "output": [
              "text"
            ]
          },
          "limit": {
            "context": 262144,
            "output": 8192
          }
        }
      }
    }
  }
}
```

This is the format of OpenCode 2. Without `limit`, OpenCode supposes that the model reads 200,000 tokens.

---

## Cline

In VS Code, open Cline, then its **Settings** (the gear). Fill in these fields under **API Configuration**. The last ones are under **Model Configuration**. Then click **Done**.

| Field | Value |
|---|---|
| API Provider | `OpenAI Compatible` |
| Base URL | `http://127.0.0.1:11380/v1` |
| OpenAI Compatible API Key | `YOUR-NADIR-KEY` |
| Model ID | `qwen-code` |
| Supports Images | `Yes` |
| Context Window Size | `262144` |
| Max Output Tokens | `8192` |

When Cline reaches Nadir, **Model ID** becomes a list of your models.

---

## Continue

Paste this in the file `~/.continue/config.yaml` of your home folder. If the file already lists models, keep it and add only the part that starts with `- name`, under `models`.

```yaml
name: Nadir
version: 1.0.0
schema: v1
models:
  - name: "qwen-code"
    provider: openai
    model: "qwen-code"
    apiBase: "http://127.0.0.1:11380/v1"
    apiKey: "YOUR-NADIR-KEY"
    roles:
      - chat
      - edit
      - apply
    capabilities:
      - tool_use
      - image_input
    defaultCompletionOptions:
      contextLength: 262144
      maxTokens: 8192
```

!!! note "Continue has stopped"
    Its authors made a last version, 2.0.0, in June 2026, and no longer maintain it.

---

## Zed

Paste this in the file `~/.config/zed/settings.json` of your home folder. If the file already has content, keep it and add only the `language_models` part.

```json
{
  "language_models": {
    "openai_compatible": {
      "Nadir": {
        "api_url": "http://127.0.0.1:11380/v1",
        "available_models": [
          {
            "name": "qwen-code",
            "max_tokens": 262144,
            "max_output_tokens": 8192,
            "capabilities": {
              "tools": true,
              "images": true,
              "parallel_tool_calls": false,
              "prompt_cache_key": false,
              "max_tokens_parameter": true
            }
          }
        ]
      }
    }
  }
}
```

The key is not in this file: in the settings of Zed, open **AI**, **LLM Providers**, **Nadir**, and enter it there (`no-key` if Nadir has none). Zed can also read it in the variable `NADIR_API_KEY`. Then choose the model at the bottom of the agent.

Zed needs `max_tokens`, what the model can read. When the model does not say it, Nadir writes 32,000.

---

## Claude Code

Paste this in the file `~/.claude/settings.json` of your home folder. Claude Code then uses this model instead of your Claude account. If the file already has content, keep it and add only the `env` part.

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:11380",
    "ANTHROPIC_AUTH_TOKEN": "YOUR-NADIR-KEY",
    "ANTHROPIC_MODEL": "qwen-code",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "qwen-code",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "qwen-code",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "qwen-code",
    "ANTHROPIC_DEFAULT_FABLE_MODEL": "qwen-code",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "262144",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "8192"
  }
}
```

To do it for one project only, use the file `.claude/settings.local.json` of this project. On a computer where Claude Code was never signed in, use the file of the home folder: with the other one, it asks for a Claude account first.

The address has no `/v1`. Each size of Claude model leads to your model, because Claude Code uses a second one for small tasks.

!!! note "Not supported by Anthropic"
    Anthropic [does not support](https://code.claude.com/docs/en/llm-gateway) Claude Code with models other than Claude. It works, but a next version may change it.

---

## Open WebUI

With an administrator account, open **Settings**, then **Connections**. Click **+**, choose **OpenAI-Compatible (Chat Completions)**, fill in the address and the key, then **Save**. The model is then in the list of a new chat.

| Field | Value |
|---|---|
| API Base URL | `http://host.docker.internal:11380/v1` |
| API Key | `YOUR-NADIR-KEY` |
| API Type | `Chat Completions` |
| Model | `qwen-code` |

This is the address for Open WebUI in Docker. All the models of Nadir appear in the list, not only this one.

---

## Other apps

Look for a “base URL”, a “server address” or a “custom provider” in the settings of your app. Use the address of the kind that your app knows: OpenAI is the most common.

| Field | Value |
|---|---|
| OpenAI address | `http://127.0.0.1:11380/v1` |
| Anthropic address | `http://127.0.0.1:11380` |
| Ollama address | `http://127.0.0.1:11380` |
| Model | `qwen-code` |
| Key | `YOUR-NADIR-KEY` |
| Context size (tokens) | `262144` |
| Tools | `Yes` |

The first answer of a model that sleeps can take minutes. If your app has a time limit, choose 300 seconds or more.

The recipes below were not tried again for this page.

!!! tip "Team LAN: keys, quotas, metrics"
    Nadir keeps a **single** optional gateway API key. For multi-key auth, per-user quotas, usage dashboards, and Prometheus scrapes, put **[LiteLLM](#litellm)** (or another proxy) **in front** of Nadir. Do not expect those features inside the Nadir UI.

---

## n8n

1. Add credentials **Header Auth** or use the OpenAI node custom base URL
2. **OpenAI** node → **Base URL:** `http://127.0.0.1:11380/v1`
3. **API Key:** `sk-local` (or your gateway key)
4. **Model:** gateway alias
5. Operation: **Message a Model** / Chat Completions

For embeddings, same base URL with an EMBEDDING alias. For long generations, increase the node timeout.

From an n8n Docker container on macOS, use `http://host.docker.internal:11380/v1`.

---

## LiteLLM

Use LiteLLM when you need **virtual keys**, **budgets/rate limits**, **spend logs**, or **Prometheus** in front of Nadir (Team LAN pattern). Nadir stays the MLX backend on loopback.

### Minimal `config.yaml`

```yaml
model_list:
  - model_name: nadir-chat
    litellm_params:
      model: openai/<gateway-alias>
      api_base: http://127.0.0.1:11380/v1
      api_key: sk-local
      timeout: 300

  - model_name: nadir-embed
    litellm_params:
      model: openai/<embedding-alias>
      api_base: http://127.0.0.1:11380/v1
      api_key: sk-local

litellm_settings:
  drop_params: true
  # Avoid waking on_demand models via LiteLLM background probes.
  background_health_checks: false
  num_retries: 0

general_settings:
  master_key: sk-litellm-master
```

!!! warning "on_demand + LiteLLM"
    Keep `background_health_checks: false` (or point health at `/health` only — never a chat completion). Set `num_retries: 0` for `on_demand` aliases so a timeout does not re-wake models across Macs. For exact token counters, request `stream_options.include_usage` where the client supports it.

### Multi-Mac example

If your Macs are on the same network, [link them in Nadir](several-macs.md) instead: LiteLLM then needs one address only. For Macs that cannot be linked, give the same public `model_name` to two Nadir hosts:

```yaml
model_list:
  - model_name: nadir-chat
    litellm_params:
      model: openai/<gateway-alias>
      api_base: http://studio-a.local:11380/v1
      api_key: sk-local
      timeout: 300
  - model_name: nadir-chat
    litellm_params:
      model: openai/<gateway-alias>
      api_base: http://studio-b.local:11380/v1
      api_key: sk-local
      timeout: 300
```

Each Mac still binds its **gateway to loopback** behind SSH/tunnel or a host firewall; only LiteLLM (or the tunnel) should be LAN-facing. Add each public Host to that Mac’s `NADIR_GATEWAY_ALLOWED_HOSTS` if the gateway bind is ever non-loopback.

Run:

```bash
pip install 'litellm[proxy]'
litellm --config config.yaml --port 4000
```

Clients then use `http://127.0.0.1:4000` with LiteLLM virtual keys. LiteLLM calls Nadir with the upstream `api_key` / loopback rules above.

### Recommended topology

```text
Team clients  →  LiteLLM :4000 (keys, quotas, /metrics)
                     ↓
              Nadir Gateway :11380 (loopback)
                     ↓
              MLX instances :11400–11500 (loopback)
```

Keep `NADIR_GATEWAY_HOST=127.0.0.1` and only expose LiteLLM on the LAN (with its own TLS/auth).

!!! tip "Prometheus"
    Scrape LiteLLM’s metrics endpoint — not Nadir. Nadir does not ship a first-class `/metrics` product surface.

---

## Overnight bulk jobs (OpenAI Batch API)

Nadir exposes a **local** OpenAI-compatible **`/v1/files`** + **`/v1/batches`** surface for chat JSONL evals — JSONL never leaves the Mac. The batch worker runs inside `python manage.py run_gateway` / `serve` (same cross-process lock as `process_gateway_batches`).

1. Upload input (streamed to disk, up to `NADIR_BATCH_FILE_MAX_MB`, default 200):

```bash
curl -sS http://127.0.0.1:11380/v1/files \
  -H "Authorization: Bearer sk-local" \
  -F purpose=batch \
  -F file=@requests.jsonl
```

2. Create a batch (`endpoint` must be `/v1/chat/completions` in v1):

```bash
curl -sS http://127.0.0.1:11380/v1/batches \
  -H "Authorization: Bearer sk-local" \
  -H "Content-Type: application/json" \
  -d '{"input_file_id":"file-…","endpoint":"/v1/chat/completions"}'
```

3. Poll status — `request_counts` updates while `in_progress`; download output/error file IDs when `completed`:

```bash
curl -sS http://127.0.0.1:11380/v1/batches/batch_… \
  -H "Authorization: Bearer sk-local"
```

Each JSONL line uses OpenAI batch shape: `custom_id`, `url`, `body` (with gateway **alias** in `body.model`). Fan-out calls the gateway with `X-Nadir-Priority: batch` so interactive chat keeps priority under load.

!!! tip "Same input file, new batch job"
    Reusing an `input_file_id` for a second batch is supported. Retention purge only deletes blobs when **no** job still references that file.

!!! note "After a gateway crash"
    On the first worker cycle after restart, orphaned `in_progress` jobs are marked `failed` (fail-closed). Re-submit the input file or use `python manage.py process_gateway_batches --reconcile-stale` if the auto worker is disabled.

Full env knobs and cancel semantics: [Nadir Gateway — Local batch jobs](nadir-gateway.md#local-batch-jobs-openai-compatible). Step-by-step E2E: [Batch runbook](gateway-runbooks/batch.md). Product scope: [ADR 008](https://github.com/assiadialeb/nadir-mlx/blob/main/adr/008-files-batches-spike.md).

For ad-hoc one-offs (no Batch API), shell/`xargs`/cron against `POST /v1/chat/completions` still works.

---

## Cursor / Claude — Nadir MCP (instance control)

Agents can list/start/stop local instances via the **Streamable HTTP MCP** server:

```bash
python manage.py run_mcp   # http://127.0.0.1:11381/mcp
```

Cursor `mcp.json`:

```json
{
  "mcpServers": {
    "nadir": {
      "url": "http://127.0.0.1:11381/mcp",
      "headers": { "Authorization": "Bearer change-me" }
    }
  }
}
```

Full tool list and ASGI mount options: [MCP server](mcp.md).

---

## Quick verification

```bash
# OpenAI shape
curl -s http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"<gateway-alias>","messages":[{"role":"user","content":"hi"}],"max_tokens":16}'

# Ollama tags
curl -s http://127.0.0.1:11380/api/tags

# Models list
curl -s http://127.0.0.1:11380/v1/models
```

If auth is enabled:

```bash
curl -s http://127.0.0.1:11380/v1/models -H "Authorization: Bearer $NADIR_GATEWAY_API_KEY"
```

## Related

- [Nadir Gateway](nadir-gateway.md) — routes, security, errors
- [Instance lifecycle](instance-lifecycle.md) — wake / idle / LRU
- [API coverage matrix](nadir-gateway-coverage-matrix.md)
- [Chat tools model matrix](chat-tools-model-matrix.md)
