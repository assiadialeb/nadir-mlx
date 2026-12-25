# Nadir MLX

**Local-first orchestrator for Apple Silicon MLX inference.**

Nadir MLX is a Django control plane that downloads Hugging Face models, launches OpenAI-compatible inference endpoints on your Mac, and benchmarks them — without sending prompts or weights to the cloud.

## Why Nadir MLX?

- **Search & download** MLX models from Hugging Face
- **Launch** one or more inference servers on dedicated ports (`11400–11500`)
- **Monitor** live logs and instance status from the browser
- **Benchmark** throughput, latency, and optional quality suites
- **Integrate** via the **Nadir Gateway** (`:11380/v1`) with any OpenAI-compatible client
- **Specialize** one loaded model under several names, each with its own instructions: `qwen-code`, `qwen-support`
- **Link several Macs**: your apps keep one address, and Nadir chooses the Mac that answers first
- **Run overnight chat evals** with local OpenAI **`/v1/files`** + **`/v1/batches`** (JSONL stays on disk; auto worker in `serve` / `run_gateway`)

Everything runs on your Macs. Model weights, logs, and local database state stay there.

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
        Proxy["/v1 proxy"]
    end

    Client[OpenAI-compatible client]
    Instances[MLX instances :11400-11500]

    Client -->|"model = gateway alias"| Gateway
    Gateway --> Router
    Gateway --> Proxy
    Proxy --> Instances
    Dashboard --> Instances
```

| Port | Service |
|------|---------|
| `11800` | Dashboard of the Mac app. From source: `8000` |
| `11380` | Nadir Gateway (`NADIR_GATEWAY_PORT`) |
| `11381` | MCP server, when it is on (`NADIR_MCP_PORT`) |
| `11382` | Link between Macs, only on a Mac that helps another one (`NADIR_LINK_PORT`) |
| `11400–11500` | MLX inference instances (auto-assigned) |

## Launch modes

| Mode | API (via gateway) |
|------|-------------------|
| **TEXT** | `POST /v1/chat/completions` |
| **MULTIMODAL** | `POST /v1/chat/completions` (vision) |
| **EMBEDDING** | `POST /v1/embeddings` |
| **RERANKER** | `POST /v1/rerank` |
| **IMAGE** | `POST /v1/images/generations` |
| **TTS** | `POST /v1/audio/speech` ([supported models](usage/voice-models.md)) |
| **STT** | `POST /v1/audio/transcriptions` ([supported models](usage/voice-models.md)) |

## Quick links

| Topic | Page |
|-------|------|
| Install the Mac app | [Installation](installation.md) |
| Install from source | [From source](from-source.md) |
| Settings and environment variables | [Configuration](configuration.md) |
| Gateway & curl examples | [Nadir Gateway](usage/nadir-gateway.md) |
| Bulk JSONL / batch jobs | [Batch runbook](usage/gateway-runbooks/batch.md) · [Integration recipes](usage/integration-recipes.md#overnight-bulk-jobs-openai-batch-api) |
| Client integrations | [Integration recipes](usage/integration-recipes.md) |
| Manage and tune the models from Claude or Cursor (MCP) | [MCP server](usage/mcp.md) |
| Gateway security | [Nadir Gateway — Security](usage/nadir-gateway.md#security) |
| Wake / idle / eviction | [Instance lifecycle](usage/instance-lifecycle.md) |
| Try the models | [Playground](usage/playground.md) |
| One model under several names, each with its own instructions | [Specialized models](usage/specialized-models.md) |
| Conversations longer than the limit of a model | [Long conversations](usage/nadir-gateway.md#long-conversations) |
| Hide personal data and secrets before a model reads them | [Protection rules](usage/protection-rules.md) |
| Follow your models in Langfuse, Grafana, Phoenix or another tool | [Monitoring tools](usage/monitoring-tools.md) |
| A key for each person, and the models of each team | [People, groups and keys](usage/people-and-keys.md) |
| Who uses what, and how much | [Usage](usage/usage.md) |
| A price for each model, and a budget for each team | [Prices and budgets](usage/prices-and-budgets.md) |
| Use the models of several Macs at one address | [Several Macs](usage/several-macs.md) |
| Save and restore Nadir | [Backups](usage/backups.md) |
| Quality benchmarks | [Quality benchmarks](usage/quality-benchmarks.md) |
| Common issues | [Troubleshooting](troubleshooting.md) |
| Contribute | [Contributing](contributing.md) |

Source code: [github.com/assiadialeb/nadir-mlx](https://github.com/assiadialeb/nadir-mlx)
