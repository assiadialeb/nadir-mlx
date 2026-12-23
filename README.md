# Nadir MLX

**Local-first orchestrator for Apple Silicon MLX inference.**

Nadir MLX is a Django control plane that downloads Hugging Face models, launches OpenAI-compatible inference endpoints on your Mac, and benchmarks them — without sending prompts or weights to the cloud. One UI for LLM, VLM, embedding, reranker, image, TTS, and STT backends on Apple Silicon.

Built for operators who want **privacy**, **predictable ports**, and a **single gateway** in front of multiple MLX instances.

**Documentation:** [https://assiadialeb.github.io/nadir-mlx/](https://assiadialeb.github.io/nadir-mlx/) · build locally with `pip install -r requirements-docs.txt && mkdocs serve`

---

## Why Nadir MLX?

Running MLX locally usually means juggling CLI commands, virtual environments, and ad-hoc scripts. Nadir MLX centralizes that workflow:

- **Search & download** MLX models from Hugging Face into `./models/`
- **Launch** one or more inference servers on dedicated ports (`11400–11500`)
- **Monitor** live logs, instance status, and optional **gateway TTFT / prompt-cache** metrics from the browser
- **Benchmark** throughput and latency with integrated [llmbenchmark](https://github.com/tcs211/llmbenchmark)
- **Route** all clients through the **Nadir Gateway** (`:11380/v1`) — OpenAI chat/embeddings/image/audio, Anthropic `/v1/messages`, Ollama façade, Responses API
- **Run overnight chat evals** with local OpenAI **`/v1/files`** + **`/v1/batches`** (JSONL on disk; worker bundled with `serve` / `run_gateway`)
- **Integrate** with any OpenAI-compatible client (curl, SDKs, Open WebUI, Claude Code, LiteLLM, etc.)

Everything runs on your machine. Model weights, logs, and SQLite/PostgreSQL state stay local.

---

## Features

| Capability | Description |
|------------|-------------|
| **Model hub browser** | Search Hugging Face, estimate RAM from quantization, download in the background |
| **Multi-instance** | Run several models in parallel on different ports |
| **Smart detection** | Auto-detect text, multimodal, embedding, reranker, and image-generation capabilities |
| **Reliable lifecycle** | Process-group shutdown + port verification on stop (no ghost listeners) |
| **Benchmarks** | Performance (llmbench), quality (platform + optional industry), complete runs |
| **Nadir Gateway** | Single `:11380/v1` entry; alias routing; `on_demand` wake + idle offload; global concurrency queue with **interactive-before-batch** priority |
| **Batch API** | OpenAI-compatible `/v1/files` + `/v1/batches` for chat JSONL; streaming upload; incremental output; auto worker |
| **Gateway façades** | Anthropic Messages, OpenAI Responses, Ollama `/api/*` on the same port as chat |
| **MCP server** | Streamable HTTP tools to list/start/stop instances (`run_mcp` / `serve --with-mcp`) |
| **Mac-fit & memory** | Download RAM estimates; layer-aware footprint before load; LRU eviction of unpinned `on_demand` instances |
| **Auth** | Django session login for the dashboard; optional gateway API key (required off loopback) |

---

## Launch modes

Nadir MLX supports seven inference backends, each exposing standard HTTP APIs:

| Mode | Backend | API |
|------|---------|-----|
| **TEXT** | [mlx-lm](https://github.com/ml-explore/mlx-lm) | `POST /v1/chat/completions` |
| **MULTIMODAL** | [mlx-vlm](https://github.com/ml-explore/mlx-vlm) | `POST /v1/chat/completions` (vision) |
| **EMBEDDING** | [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) | `POST /v1/embeddings` |
| **RERANKER** | local-reranker + custom Jina server | `POST /v1/rerank` |
| **IMAGE** | [mflux](https://github.com/filipstrand/mflux) | `POST /v1/images/generations` |
| **TTS** | [mlx-audio](https://github.com/Blaizzy/mlx-audio) (Kokoro) | `POST /v1/audio/speech` |
| **STT** | [mlx-audio](https://github.com/Blaizzy/mlx-audio) (Whisper / Parakeet) | `POST /v1/audio/transcriptions` |

Reranker routing is automatic:

- **`jinaai/jina-reranker-v3-mlx`** style models → [local-reranker](https://github.com/olafgeibig/local-reranker)
- **`JinaForRanking`** mlx-community models (e.g. mxfp4) → built-in `reranker_server.py`

Image routing is automatic from the model folder name:

- **FLUX.1** (`flux`, `schnell`, `dev`, `krea`) → `Flux1` via mflux
- **Z-Image Turbo** → `ZImageTurbo`
- **FLUX.2 Klein** → `Flux2Klein`
- **Qwen-Image** → `QwenImage`

Quantization (`4bit`, `8bit`, …) is inferred from the folder name when present.

---

## Architecture

```mermaid
flowchart TB
    subgraph UI["Django control plane :8000"]
        Dashboard[Dashboard]
        Search[HF Search]
        Benchmark[Benchmarks]
    end

    subgraph Gateway["Nadir Gateway :11380"]
        Router[alias router]
        Proxy["/v1 proxy + façades"]
        Batch["/v1/files + /v1/batches"]
    end

    subgraph Orchestrator["orchestrator/"]
        SM[server_manager]
        DL[downloader]
        MU[model_utils]
    end

    subgraph Instances["MLX instances :11400-11500"]
        TEXT[mlx-lm]
        VLM[mlx-vlm]
        EMB[embedding_server]
        RR[reranker_server]
        IMG[image_server]
        TTS[tts_server]
        STT[stt_server]
    end

    Client[OpenAI-compatible client]
    Models[(./models/)]
    Logs[(./logs/)]
    DB[(db.sqlite3)]

    Client -->|"model = gateway alias"| Gateway
    Gateway --> Router
    Router --> DB
    Gateway --> Proxy
    Gateway --> Batch
    Batch --> Proxy
    Proxy --> Instances
    Dashboard --> SM
    Search --> DL
    DL --> Models
    SM --> TEXT & VLM & EMB & RR & IMG & TTS & STT
    SM --> Logs
    UI --> DB
    Benchmark --> Instances
```

See [Nadir Gateway](docs/usage/nadir-gateway.md) for the control-plane vs data-plane split. Ollama-like wake on demand and idle offload: [instance lifecycle](docs/usage/instance-lifecycle.md). Client recipes (Open WebUI, Continue, Cursor, Claude Code, n8n, LiteLLM): [integration recipes](docs/usage/integration-recipes.md). Overnight chat evals: local OpenAI [`/v1/files` + `/v1/batches`](docs/usage/integration-recipes.md#overnight-bulk-jobs-openai-batch-api) (JSONL on disk, auto worker with `serve`).

**Port allocation**

| Port | Service |
|------|---------|
| `8000` | Django admin UI |
| `11380` | Nadir Gateway (`NADIR_GATEWAY_PORT`) — OpenAI, Anthropic, Ollama, batch |
| `11381` | Nadir MCP (`NADIR_MCP_PORT`, optional — `run_mcp`) |
| `11400–11500` | MLX inference instances (auto-assigned) |

---

## Installation

### Prerequisites

| Item | Requirement |
|------|-------------|
| Hardware | Apple Silicon Mac (M1–M4) |
| OS | macOS 14+ |
| Python | **3.12.x** recommended (mflux, local-reranker, lm-eval) |
| Disk | Model-dependent — plan tens of GB per large checkpoint |
| Optional | **ffmpeg** (`brew install ffmpeg`) for STT on M4A/WebM |

### 1. Clone the repository

```bash
git clone https://github.com/assiadialeb/nadir-mlx.git
cd nadir-mlx
```

### 2. Create a virtual environment

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
```

### 3. Install core dependencies

Required for the dashboard, gateway, inference launchers, and **performance** benchmarks:

```bash
pip install -r requirements.txt
```

> **Python 3.14 + local-reranker**  
> `local-reranker` pins `Python <3.14`. If pip refuses the install:
> ```bash
> pip install -r requirements.txt --ignore-requires-python
> ```

### 4. Install quality benchmarks (optional)

Required only for **industry** quality tasks (IFEval, GSM8K via [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)). Platform quality suites run without this extra.

```bash
pip install -r requirements-quality.txt
```

This installs `lm-eval[api]`, plus `langdetect` and `immutabledict` (IFEval task dependencies not pulled in by lm-eval alone).

| Install set | Enables |
|-------------|---------|
| `requirements.txt` only | Dashboard, gateway, perf benchmarks, platform quality suites |
| `+ requirements-quality.txt` | Industry presets (`industry_lite`: IFEval + GSM8K ×100) |
| `+ requirements-image.txt` | IMAGE mode (mflux), see below |

See [docs/usage/quality-benchmarks.md](docs/usage/quality-benchmarks.md) for presets, runtime expectations, and troubleshooting.

#### Install image generation (optional)

Required only for **IMAGE** mode (mflux):

```bash
pip install --no-deps -r requirements-image.txt
```

> **Not guaranteed for now.** mflux 0.25.x officially requires `mlx<0.33` and `huggingface_hub<2.0`, older than the versions in `requirements.txt`. Keep `--no-deps`: without it pip downgrades or refuses the core stack.

### 5. Configure environment

```bash
cp .env.example .env
```

Edit `.env` as needed. Optional for a quick local start: if `DJANGO_SECRET_KEY` is unset, the first process generates `data/django_secret_key` (mode `600`). Production-like installs should set an explicit key and `DJANGO_DEBUG=false` with matching `DJANGO_CSRF_TRUSTED_ORIGINS`.

PostgreSQL is optional — SQLite is the default when `NADIR_DB_HOST` is unset. For production or multi-user setups, point `NADIR_DATABASE_URL` or the `NADIR_DB_*` variables at an external PostgreSQL instance. See `.env.example`.

### 6. Start UI + gateway

```bash
python manage.py serve
# optional MCP: python manage.py serve --with-mcp
```

`serve` runs `migrate` and `collectstatic` automatically, then starts the Django UI (**8000**) and the OpenAI-compatible gateway (**11380**). Ctrl+C stops both but keeps the model servers running; `python manage.py stop` stops everything. Create an admin when ready: `python manage.py createsuperuser`. Separate `runserver` / `run_gateway` terminals still work if you prefer (`collectstatic` is required when `DJANGO_DEBUG=false`).

Open **http://127.0.0.1:8000** and sign in with your superuser account.

Operator guide (all launch modes — chat, embeddings, rerank, image, TTS, STT): **[docs/usage/nadir-gateway.md](docs/usage/nadir-gateway.md)**.

Client recipes (Open WebUI, Continue, Cursor, Claude Code, n8n, LiteLLM): **[docs/usage/integration-recipes.md](docs/usage/integration-recipes.md)**.

IDE control (list/start/stop instances via Streamable HTTP MCP): `python manage.py run_mcp` or `serve --with-mcp` — see **[docs/usage/mcp.md](docs/usage/mcp.md)**.

Health check:

```bash
curl http://127.0.0.1:11380/health
curl http://127.0.0.1:11380/v1/models
```

Use **`http://127.0.0.1:11380/v1`** as `api_base` in your client. Pass the **gateway alias** (shown on each server card) in the `model` field. The gateway **wakes** `on_demand` instances on first request and **stops** them after idle time — see [instance-lifecycle.md](docs/usage/instance-lifecycle.md). For cold starts, set client timeouts ≥ `NADIR_GATEWAY_WAKE_TIMEOUT_SECONDS` (default 300s).

```bash
curl http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<gateway-alias>",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 128
  }'
```

Environment variables (see `.env.example` and **[docs/configuration.md](docs/configuration.md)** for the full list):

| Variable | Default | Description |
|----------|---------|-------------|
| `NADIR_GATEWAY_HOST` | `127.0.0.1` | Gateway bind address |
| `NADIR_GATEWAY_PORT` | `11380` | Gateway port (must stay outside `11400–11500`) |
| `NADIR_GATEWAY_PROXY_TIMEOUT_SECONDS` | `300` | Upstream proxy timeout |
| `NADIR_GATEWAY_MAX_CONCURRENT_GLOBAL` | `8` | Cross-instance cap; interactive traffic preferred over `X-Nadir-Priority: batch` |
| `NADIR_GATEWAY_BATCH_MAX_SHARE` | `0.5` | Max share of the global pool for batch-priority requests |
| `NADIR_GATEWAY_BATCH_WORKER_ENABLED` | `true` | Drain `/v1/batches` inside `serve` / `run_gateway` |
| `NADIR_GATEWAY_ROUTE_CACHE_TTL_SECONDS` | `20` | In-memory alias / models cache TTL |
| `NADIR_GATEWAY_WAKE_TIMEOUT_SECONDS` | `300` | Max wait for an `on_demand` instance to become healthy after wake |
| `NADIR_GATEWAY_WAKE_POLL_INTERVAL_SECONDS` | `1` | Health poll interval during wake |
| `NADIR_IDLE_OFFLOAD_ENABLED` | `true` | Background watcher stops idle `on_demand` instances |
| `NADIR_IDLE_CHECK_INTERVAL_SECONDS` | `60` | How often idle candidates are evaluated |
| `NADIR_LRU_EVICTION_ENABLED` | `true` | Evict LRU `on_demand` instances when memory is tight before a load |
| `NADIR_MEMORY_RESERVE_GB` | `4` | Free-memory headroom (GiB) kept for LRU decisions |
| `NADIR_BATCH_RETENTION_DAYS` | `30` | Purge terminal batch jobs; shared input files kept while referenced |

### 7. Download and launch a model

1. Go to **Search** and find a model (e.g. `mlx-community/Qwen2.5-7B-Instruct-4bit`)
2. Click **Download** — files land in `./models/<model-name>/`
3. On the **Dashboard**, pick a launch mode, set the **gateway alias**, and click **Start**
4. Point your client at **`http://127.0.0.1:11380/v1`** with that alias (direct `:114xx` ports are for debugging only)

---

## Usage examples

### Chat completions (TEXT mode)

```bash
curl http://127.0.0.1:11437/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default_model",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 128
  }'
```

### Embeddings (EMBEDDING mode)

```bash
curl http://127.0.0.1:11438/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default_model",
    "input": ["Local embeddings on Apple Silicon"]
  }'
```

### Rerank (RERANKER mode)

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

### Image generation (IMAGE mode)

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

### Text-to-speech (TTS mode)

Kokoro requires **`misaki[en]`** for G2P (English + espeak for French, Spanish, etc.). It is included in `requirements.txt`; after upgrading dependencies, **restart the TTS server**.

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

List installed Kokoro voices: `GET /v1/audio/voices`.

### Speech-to-text (STT mode)

Supported backends via mlx-audio: **Whisper** and **Parakeet** (e.g. `mlx-community/parakeet-tdt-0.6b-v3`). Recommended Whisper model: `mlx-community/whisper-large-v3-turbo-asr-fp16`. Legacy `whisper-*-mlx` checkpoints work after Nadir MLX bootstraps tokenizer/processor files from OpenAI. `/v1/audio/translations` remains Whisper-only.

WAV and MP3 uploads are decoded in memory (no temp re-encode). For **M4A / WebM / AAC**, install **ffmpeg** on the host: `brew install ffmpeg`.

```bash
curl http://127.0.0.1:11442/v1/audio/transcriptions \
  -F "file=@sample.wav" \
  -F "model=whisper-large-v3-turbo-asr-fp16" \
  -F "response_format=json"
```

### Nadir Gateway

**Recommended:** point clients at the **Nadir Gateway** (`http://127.0.0.1:11380/v1`) using gateway aliases — one `api_base` for TEXT, EMBEDDING, RERANKER, IMAGE, TTS, and STT.

See **[docs/usage/nadir-gateway.md](docs/usage/nadir-gateway.md)** for curl samples per launch mode, environment variables, and troubleshooting (`404`, `503`, wrong route for mode). For bulk JSONL evals, see the **[batch runbook](docs/usage/gateway-runbooks/batch.md)** and **[integration recipes](docs/usage/integration-recipes.md#overnight-bulk-jobs-openai-batch-api)** (`/v1/files`, `/v1/batches`, streaming upload, incremental progress).

#### Direct instance port (debugging)

The usage examples above call each backend on its `:114xx` port. That is useful for debugging a single server. For day-to-day use, prefer the gateway so aliases stay stable and instance ports stay private.

---

## Project structure

```
nadir-mlx/
├── manage.py                 # Django entrypoint
├── mlx_orchestrator/         # Django project settings
├── orchestrator/             # Main application
│   ├── server_manager.py     # Start / stop / port management
│   ├── downloader.py         # Hugging Face downloads
│   ├── model_utils.py        # Capability detection
│   ├── embedding_server.py   # OpenAI-compatible embeddings
│   ├── reranker_server.py    # JinaForRanking rerank API
│   ├── image_server.py       # OpenAI-compatible image generation (mflux)
│   ├── tts_server.py         # OpenAI-compatible TTS (Kokoro / mlx-audio)
│   ├── stt_server.py         # OpenAI-compatible STT (Whisper / Parakeet / mlx-audio)
│   ├── image_model_loader.py # mflux model routing & inference helpers
│   ├── mlx_*_launcher.py     # Subprocess entrypoints
│   ├── batch_services.py     # OpenAI batch jobs + file metadata
│   ├── batch_file_store.py   # Local JSONL blob store
│   ├── gateway_batch_worker.py # Auto batch worker (run_gateway lifespan)
│   ├── gateway/              # Nadir Gateway (FastAPI: OpenAI, Anthropic, Ollama, batch)
│   ├── benchmark_service.py  # llmbenchmark integration
│   └── vendor/llmbench.py    # Vendored benchmark CLI
├── models/                   # Downloaded weights (gitignored)
├── logs/                     # Instance & benchmark logs (gitignored)
├── requirements.txt          # Core stack (required)
├── requirements-image.txt    # Optional image generation (install with --no-deps)
└── requirements-quality.txt  # Optional lm-eval industry benchmarks
```

---

## Configuration

| Path | Purpose |
|------|---------|
| `./models/` | Hugging Face model checkpoints |
| `./logs/` | Server stdout and benchmark JSON results |
| `./db.sqlite3` | Django ORM (downloads, instances, benchmarks); `-wal` and `-shm` files next to it belong to it |
| `./venv/` | Python virtual environment |

Port range for inference instances defaults to **11400–11500**. The orchestrator UI runs on **8000** by default. The Nadir Gateway runs on **11380** (`NADIR_GATEWAY_PORT`).

Instance form fields, lifecycle (`ops`), and **Advanced (JSON)** keys per launch mode: **[docs/usage/server-config-reference.md](docs/usage/server-config-reference.md)**.

---

## Benchmarks

From the dashboard, start a benchmark against any **RUNNING** TEXT or MULTIMODAL instance:

- **Quick** — smoke test (~1 min)
- **Standard** — balanced profile
- **Full** — exhaustive run
- **Customize** — your own lengths, number of requests, and requests at the same time

Results are stored in `logs/benchmarks/` and displayed with TTFT, tokens/sec, and latency percentiles.

### Quality & complete benchmarks

Three modes are available from the benchmark form:

| Mode | What it measures |
|------|------------------|
| **Speed** | TTFT, latency, tok/s (llmbench) |
| **Quality** | Industry tasks + Nadir platform suites |
| **Both** | Speed first, then quality on the same instance |

Industry metrics require the optional install from step 4 (`requirements-quality.txt`). Platform suites (regex, JSON schema, contains checks) run with the core install only.

Industry tasks use the Nadir gateway chat-completions API (`local-chat-completions`); MMLU and other loglikelihood tasks are excluded from `industry_lite`. A full quality run can take **30+ minutes** on a Mac Studio.

See [docs/usage/quality-benchmarks.md](docs/usage/quality-benchmarks.md) for presets, artifacts, and interpretation.

### History & charts

Open **Benchmarks → History** (`/benchmark/history/`) to:

- Filter runs by model name, instance, launch mode, target type, status, or bench preset
- Paginate through past runs with key metrics (TTFT p50, aggregate tok/s)
- Plot metric evolution over time (TTFT, latency p50/p95, throughput) when at least two completed runs match the filters

Filter from a model card via **Historique bench**, or from a run detail page via **Model history**.

### MLX vs external compare

Use **MLX vs external compare** (`/benchmark/compare/`) to align two completed runs that share the same llmbench preset:

1. Run **Standard** (or the same custom preset) on a local MLX instance (`INSTANCE` target).
2. Run the identical preset against Ollama or another API (`ENDPOINT` target, e.g. `localhost:11434`).
3. Open the compare page — suggested pairs appear automatically when presets match.
4. Review overlay charts (TTFT, aggregate tok/s) and the side-by-side scenario table.
5. **Export JSON snapshot** for archival or sharing (no cloud upload — file downloads locally).

Example workflow:

```bash
# MLX instance already running on :11446
# 1) Benchmark → Standard preset → INSTANCE
# 2) Benchmark → Standard preset → Another program, port 11434
# 3) Benchmark → MLX vs external compare → pick pair → Export JSON
```

---

## Privacy & security

- **No outbound telemetry** — Nadir MLX does not phone home or use cloud analytics (optional **local** gateway TTFT / cache metrics stay in your DB and Activity page only)
- **Local processing** — inference never leaves your Mac (except Hugging Face downloads you trigger)
- **Session auth** — protect the dashboard with Django users
- **Loopback by default** — gateway and MLX instances bind to `127.0.0.1`; prefer the gateway for clients and keep inference ports private
- **Gateway guards** — Trusted Host, Origin allowlist, JSON Content-Type check; API key required for non-loopback gateway binds (see [Nadir Gateway — Security](docs/usage/nadir-gateway.md#security))

---

## Troubleshooting

**Port still in use after stop**

The stop flow waits up to `MLX_STOP_PORT_RELEASE_TIMEOUT_SECONDS` (default **12**) for the kernel to release the port. If it still fails:

```bash
lsof -nP -iTCP:<PORT> -sTCP:LISTEN
kill -9 <PID>
```

The UI verifies port release before marking an instance as stopped. During a manual stop, the health watchdog pauses for that instance to avoid races with auto-restart.

**Model download stuck**

Check `./logs/` and the Downloads section on the dashboard. Incomplete folders in `./models/` are detected automatically on restart.

**Reranker fails to load**

- `jina-reranker-v3-mlx` → needs separate `projector.safetensors`
- `JinaForRanking` mxfp4 models → handled by `reranker_server.py` (projector extracted from bundled weights)

---

## Roadmap

- [ ] Docker Compose deployment (web + worker split)
- [ ] Hugging Face search filters for embedding / rerank models
- [x] Health checks and auto-restart for crashed instances
- [x] API key auth on the Nadir Gateway (optional on loopback; required off-loopback)
- [x] Local OpenAI `/v1/files` + `/v1/batches` for chat JSONL (MLX-132 / MLX-133)
- [x] Gateway TTFT / prompt-cache telemetry + Anthropic `cache_read_input_tokens` parity (MLX-122 / MLX-134)
- [ ] Batch resume/checkpoint, embeddings batch endpoint, batch webhooks (see [ADR 008](adr/008-files-batches-spike.md))
- [ ] Native auth on third-party mlx-lm / mlx-vlm servers (today: loopback + gateway only)

---

## License

Nadir MLX is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0).

Third-party components retain their own licenses (`mlx-lm`, `mlx-vlm`, `local-reranker`, etc.).

---

## Contributing

Issues and pull requests are welcome on [GitHub](https://github.com/assiadialeb/nadir-mlx).

```bash
# Run migrations after pulling
python manage.py migrate

# Create a branch
git checkout -b feat/my-feature
```

---

<p align="center">
  <sub>Nadir MLX · Apple Silicon · Privacy-first · OpenAI-compatible APIs</sub>
</p>
