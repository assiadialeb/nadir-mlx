# Nadir MLX

**Local-first orchestrator for Apple Silicon MLX inference.**

Nadir MLX is a Django control plane that downloads Hugging Face models, launches OpenAI-compatible inference endpoints on your Mac, and benchmarks them — without sending prompts or weights to the cloud. One UI for LLM, VLM, embedding, reranker, image, TTS, and STT backends on Apple Silicon.

Built for operators who want **privacy**, **predictable ports**, and a **single gateway** in front of multiple MLX instances.

**Documentation:** [https://assiadialeb.github.io/nadir-mlx/](https://assiadialeb.github.io/nadir-mlx/) · build locally with `pip install -r requirements-docs.txt && mkdocs serve`

---

## Why Nadir MLX?

Running MLX locally usually means juggling CLI commands, virtual environments, and ad-hoc scripts. Nadir MLX centralizes that workflow:

- **Search & download** MLX models from Hugging Face
- **Launch** one or more inference servers on dedicated ports (`11400–11500`)
- **Monitor** live logs, instance status, and optional **gateway TTFT / prompt-cache** metrics from the browser
- **Benchmark** throughput and latency with integrated [llmbenchmark](https://github.com/tcs211/llmbenchmark)
- **Route** all clients through the **Nadir Gateway** (`:11380/v1`) — OpenAI chat/embeddings/image/audio, Anthropic `/v1/messages`, Ollama façade, Responses API
- **Run overnight chat evals** with local OpenAI **`/v1/files`** + **`/v1/batches`** (JSONL on disk; worker bundled with `serve` / `run_gateway`)
- **Integrate** with any OpenAI-compatible client (curl, SDKs, Open WebUI, Claude Code, LiteLLM, etc.)

Everything runs on your Macs. Model weights, logs, and SQLite/PostgreSQL state stay local.

---

## Installation

You need a Mac with Apple Silicon and macOS 15 or later.

1. Download the `.dmg` from the [latest release](https://github.com/assiadialeb/nadir-mlx/releases/latest).
2. Drag **Nadir-MLX** to **Applications**, and open it. The app is not signed by Apple yet: the [installation page](docs/installation.md#if-macos-does-not-open-the-app) shows how to allow it.
3. Choose a first model. It starts by itself when it is downloaded.

Then enter this address in your apps: `http://127.0.0.1:11380/v1`.

To contribute, or to run Nadir without the app: [installation from source](docs/from-source.md).

---

## Features

| Capability | Description |
|------------|-------------|
| **Model hub browser** | Search Hugging Face, estimate RAM from quantization, download in the background |
| **Multi-instance** | Run several models in parallel on different ports |
| **Smart detection** | Auto-detect text, multimodal, embedding, reranker, and image-generation capabilities |
| **Reliable lifecycle** | Process-group shutdown + port verification on stop (no ghost listeners) |
| **Playground** | Try a running model without another app: chat, with pictures, create images, hear a text, and transcribe a sound. Skills teach a model a task, and a model can act with the tools of Nadir or of other MCP servers when you agree |
| **Benchmarks** | Performance (llmbench), quality (platform + optional industry), complete runs |
| **Nadir Gateway** | Single `:11380/v1` entry; alias routing; `on_demand` wake + idle offload; global concurrency queue with **interactive-before-batch** priority |
| **Specialized models** | One loaded model under several names, each with its own instructions and settings: `qwen-code`, `qwen-support` ([examples](docs/usage/specialized-models.md)) |
| **Protection rules** | Hide or refuse personal data, secrets, forbidden words and requests that are too long, for the models you choose ([how it works](docs/usage/protection-rules.md)) |
| **Monitoring tools** | Send the measures of your models to Langfuse, Grafana, Phoenix or other tools, several at once, and the texts, with private data hidden, for those that you choose ([how it works](docs/usage/monitoring-tools.md)) |
| **People, groups and keys** | A key for each person and each app, and the models that each team can use ([how it works](docs/usage/people-and-keys.md)) |
| **Usage** | Tokens, images and sound by person, group and model, without keeping what is written ([what is counted](docs/usage/usage.md)) |
| **Prices and budgets** | A price for each model, a monthly budget for each person or team ([full example](docs/usage/prices-and-budgets.md)) |
| **Several Macs** | One address, one key and one list of models for all your Macs. Nadir chooses the Mac that answers first, and continues when one stops ([how it works](docs/usage/several-macs.md)) |
| **Batch API** | OpenAI-compatible `/v1/files` + `/v1/batches` for chat JSONL; streaming upload; incremental output; auto worker |
| **Gateway façades** | Anthropic Messages, OpenAI Responses, Ollama `/api/*` on the same port as chat |
| **MCP server** | Claude, Cursor and others can start, stop, tune and measure the models (`serve --with-mcp`) |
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
| **TTS** | [mlx-audio](https://github.com/Blaizzy/mlx-audio) (Kokoro / Qwen3-TTS) | `POST /v1/audio/speech` |
| **STT** | [mlx-audio](https://github.com/Blaizzy/mlx-audio) (Whisper / Parakeet / Qwen3-ASR / Voxtral Mini Realtime) | `POST /v1/audio/transcriptions` |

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
    subgraph UI["Django control plane"]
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

See [Nadir Gateway](docs/usage/nadir-gateway.md) for the control-plane vs data-plane split. Ollama-like wake on demand and idle offload: [instance lifecycle](docs/usage/instance-lifecycle.md). Client recipes (Open WebUI, Continue, Zed, Claude Code, n8n, LiteLLM): [integration recipes](docs/usage/integration-recipes.md). Overnight chat evals: local OpenAI [`/v1/files` + `/v1/batches`](docs/usage/integration-recipes.md#overnight-bulk-jobs-openai-batch-api) (JSONL on disk, auto worker with `serve`).

**Port allocation**

| Port | Service |
|------|---------|
| `11800` | Dashboard of the Mac app. From source: `8000` |
| `11380` | Nadir Gateway (`NADIR_GATEWAY_PORT`) — OpenAI, Anthropic, Ollama, batch |
| `11381` | Nadir MCP (`NADIR_MCP_PORT`, optional — `run_mcp`) |
| `11382` | Link between Macs (`NADIR_LINK_PORT`), only on a Mac that helps another one |
| `11400–11500` | MLX inference instances (auto-assigned) |

---

## Usage

Point clients at the **Nadir Gateway** (`http://127.0.0.1:11380/v1`) using gateway aliases — one `api_base` for TEXT, EMBEDDING, RERANKER, IMAGE, TTS, and STT.

See **[docs/usage/nadir-gateway.md](docs/usage/nadir-gateway.md)** for curl samples per launch mode, environment variables, and troubleshooting (`404`, `503`, wrong route for mode). For bulk JSONL evals, see the **[batch runbook](docs/usage/gateway-runbooks/batch.md)** and **[integration recipes](docs/usage/integration-recipes.md#overnight-bulk-jobs-openai-batch-api)** (`/v1/files`, `/v1/batches`, streaming upload, incremental progress).

To call one server without the gateway, for debugging: [Direct examples](docs/usage/direct-examples.md).

---

## Project structure

```text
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
│   ├── tts_server.py         # OpenAI-compatible TTS (mlx-audio)
│   ├── stt_server.py         # OpenAI-compatible STT (mlx-audio)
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
└── requirements-image.txt    # Optional image generation (install with --no-deps)
```

---

## Configuration

| Path | Purpose |
|------|---------|
| `./models/` | Hugging Face model checkpoints |
| `./logs/` | Server stdout and benchmark JSON results |
| `./db.sqlite3` | Django ORM (downloads, instances, benchmarks); `-wal` and `-shm` files next to it belong to it |
| `./venv/` | Python virtual environment |

Port range for inference instances defaults to **11400–11500**. The dashboard runs on **11800** with the Mac app, and on **8000** from source. The Nadir Gateway runs on **11380** (`NADIR_GATEWAY_PORT`).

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

Four modes are available from the benchmark form:

| Mode | What it measures |
|------|------------------|
| **Speed** | TTFT, latency, tok/s (llmbench) |
| **Quality** | Industry tasks + Nadir platform suites |
| **Both** | Speed first, then quality on the same instance |
| **Conversation** | Whether the model reads a long conversation again at each message |

The industry tasks (IFEval, GSM8K) are included, also in the Mac app. The first time, Nadir downloads their questions (about 20 MB).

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
