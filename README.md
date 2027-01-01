# Nadir MLX

**Run AI models on your Mac, for all your apps.**

Nadir-MLX is an app for Mac with Apple Silicon. It downloads the models, runs them on your Mac, and gives your apps one address to use them. Your questions and your files are not sent to the cloud.

- **Find** the models that suit your Mac, and download them from Hugging Face
- **Start** several models at once: chat, reading images, translation, search, ranking, image creation, voice and transcription
- **Use them** in your apps, at one address that works like OpenAI, Anthropic and Ollama
- **Specialize** one model under several names, each with its own instructions, skills and tools: `qwen-code`, `qwen-support`
- **Protect** personal data and secrets before a model reads them
- **Share** with a team: a key for each person, the usage and the budgets
- **Link several Macs**: your apps keep one address, and Nadir chooses the Mac that answers first
- **Run a model that is too large for one Mac**: Nadir [shares it between several](docs/usage/several-macs.md#one-model-shared-between-several-macs)
- **Measure** the speed and the quality of your models
- **Leave long work for the night**: [hundreds of questions in one file](docs/usage/gateway-runbooks/batch.md)

---

## Installation

You need a Mac with Apple Silicon and macOS 15 or later.

1. Download the `.dmg` from the [latest release](https://github.com/assiadialeb/nadir-mlx/releases/latest).
2. Drag **Nadir-MLX** to **Applications**, and open it. The app is not signed by Apple yet: the [installation page](docs/installation.md#if-macos-does-not-open-the-app) shows how to allow it.
3. Choose a first model. It starts by itself when it is downloaded.

Then enter this address in your apps: `http://127.0.0.1:11380/v1`.

The app updates itself when you ask. Everything is explained in the **[documentation](https://assiadialeb.github.io/nadir-mlx/)**.

---

## Features

| Capability | Description |
|------------|-------------|
| **Find a model** | Search Hugging Face, and see what suits the memory of your Mac before you download ([details](docs/usage/model-catalog-mac-fit.md)) |
| **One address** | `http://127.0.0.1:11380/v1` for all the models, for apps made for OpenAI, Anthropic or Ollama ([details](docs/usage/nadir-gateway.md)) |
| **Memory** | A model can sleep when nobody uses it, and wake up at the first question ([details](docs/usage/instance-lifecycle.md)) |
| **Playground** | Try a running model without another app: chat, with images or not, translate, create images, hear a text, and transcribe a sound. Skills teach a model a task, and a model can act with the tools of Nadir or of other MCP servers when you agree |
| **Specialized models** | One loaded model under several names, each with its own instructions and settings: `qwen-code`, `qwen-support` ([examples](docs/usage/specialized-models.md)) |
| **Protection rules** | Hide or refuse personal data, secrets, forbidden words and requests that are too long, for the models you choose ([how it works](docs/usage/protection-rules.md)) |
| **Monitoring tools** | Send the measures of your models to Langfuse, Grafana, Phoenix or other tools, several at once, and the texts, with private data hidden, for those that you choose ([how it works](docs/usage/monitoring-tools.md)) |
| **People, groups and keys** | A key for each person and each app, and the models that each team can use ([how it works](docs/usage/people-and-keys.md)) |
| **Usage** | Tokens, images and sound by person, group and model, without keeping what is written ([what is counted](docs/usage/usage.md)) |
| **Prices and budgets** | A price for each model, a monthly budget for each person or team ([full example](docs/usage/prices-and-budgets.md)) |
| **Several Macs** | One address, one key and one list of models for all your Macs. Nadir chooses the Mac that answers first, and continues when one stops ([how it works](docs/usage/several-macs.md)) |
| **Large models** | One model shared between several Macs. Nadir chooses the parts and the fastest link, and can use RDMA by Thunderbolt between two Macs with the same chip (experimental) ([how it works](docs/usage/several-macs.md#one-model-shared-between-several-macs)) |
| **Overnight jobs** | Hundreds of questions in one file, as with the Batch API of OpenAI ([full example](docs/usage/gateway-runbooks/batch.md)) |
| **MCP server** | Claude, Cursor and others can start, stop, tune and measure the models ([how to](docs/usage/mcp.md)) |
| **Benchmarks** | Speed, quality and long conversations, with the history and comparisons ([details](docs/usage/quality-benchmarks.md)) |

---

## Privacy and security

- **Nothing is sent about you.** Nadir contacts Hugging Face for the models that you ask for, and GitHub for the updates. A monitoring tool or an MCP server receives data only if you add it.
- **Only this Mac can use it** until you open it to your network, and Nadir then asks for a key.
- Details: [security of the gateway](docs/usage/nadir-gateway.md#security).

A problem? See [Troubleshooting](docs/troubleshooting.md).

---

## Models and engines

| Kind | Backend | API |
|------|---------|-----|
| **TEXT** | [mlx-lm](https://github.com/ml-explore/mlx-lm) | `POST /v1/chat/completions` |
| **MULTIMODAL** | [mlx-vlm](https://github.com/ml-explore/mlx-vlm) | `POST /v1/chat/completions` (vision, translation) |
| **EMBEDDING** | [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) | `POST /v1/embeddings` |
| **RERANKER** | Built-in server for Qwen3-Reranker and Jina v3 | `POST /v1/rerank` |
| **IMAGE** | [mflux](https://github.com/filipstrand/mflux) | `POST /v1/images/generations` |
| **TTS** | [mlx-audio](https://github.com/Blaizzy/mlx-audio) (Kokoro / Qwen3-TTS) | `POST /v1/audio/speech` |
| **STT** | [mlx-audio](https://github.com/Blaizzy/mlx-audio) (Whisper / Parakeet / Qwen3-ASR / Voxtral Mini Realtime) | `POST /v1/audio/transcriptions` |

Reranker routing is automatic:

- **`Qwen3-Reranker`** text models (Apache 2.0) → built-in `reranker_server.py`
- **`JinaForRanking`** models (CC BY-NC 4.0: no commercial use without an agreement) → built-in `reranker_server.py`

Image routing is automatic from the model folder name:

- **FLUX.1** (`flux`, `schnell`, `dev`, `krea`) → `Flux1` via mflux
- **Z-Image Turbo** → `ZImageTurbo`
- **FLUX.2 Klein** → `Flux2Klein`
- **Qwen-Image** → `QwenImage`

Quantization (`4bit`, `8bit`, …) is inferred from the folder name when present.

---

## For developers

Nadir is made of a Django project (the pages), a FastAPI gateway, and a Swift app around them. To run it without the app, see [From source](docs/from-source.md); to change it, see [Contributing](docs/contributing.md).

```mermaid
flowchart TB
    subgraph UI["Pages (Django)"]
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

```text
nadir-mlx/
├── manage.py                 # Django entrypoint
├── mlx_orchestrator/         # Django project settings
├── orchestrator/             # Main application
│   ├── server_manager.py     # Start / stop / port management
│   ├── downloader.py         # Hugging Face downloads
│   ├── model_utils.py        # Capability detection
│   ├── embedding_server.py   # OpenAI-compatible embeddings
│   ├── reranker_server.py    # Ranking API (Qwen3-Reranker, Jina v3)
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
├── requirements.txt          # Everything the app needs (install with --no-deps)
└── requirements-dev.txt      # Tests and documentation, for contributors
```

---

## License

Nadir MLX is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0).

Third-party components retain their own licenses (`mlx-lm`, `mlx-vlm`, `local-reranker`, etc.).

---

## Contributing

Issues and pull requests are welcome on [GitHub](https://github.com/assiadialeb/nadir-mlx). Start with [Contributing](docs/contributing.md).
