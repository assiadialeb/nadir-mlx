# Nadir MLX

**Run AI models on your Mac, for all your apps.**

Nadir-MLX is an app for Mac with Apple Silicon. It downloads the models, runs them on your Mac, and gives your apps one address to use them. Your questions and your files are not sent to the cloud.

[Install Nadir-MLX](installation.md){ .md-button .md-button--primary }

## What it does

- **Find** the models that suit your Mac, and download them from Hugging Face
- **Start** several models at once: chat, reading images, translation, search, ranking, image creation, voice and transcription
- **Use them** in your apps, at one address that works like OpenAI, Anthropic and Ollama
- **Specialize** one model under several names, each with its own instructions, skills and tools: `qwen-code`, `qwen-support`
- **Protect** personal data and secrets before a model reads them
- **Share** with a team: a key for each person, the usage and the budgets
- **Link several Macs**: your apps keep one address, and Nadir chooses the Mac that answers first
- **Run a model that is too large for one Mac**: Nadir [shares it between several](usage/several-macs.md#one-model-shared-between-several-macs)
- **Measure** the speed and the quality of your models
- **Leave long work for the night**: [hundreds of questions in one file](usage/gateway-runbooks/batch.md)

## How it works

```mermaid
flowchart LR
    Apps["Your apps"] --> Gateway["Nadir-MLX<br/>one address, one key"]
    Gateway --> Chat["Chat and images"]
    Gateway --> Search["Search and ranking"]
    Gateway --> Images["Image creation"]
    Gateway --> Sound["Voice and transcription"]
    Gateway -.-> Mac["Your other Macs"]
```

Your apps talk to `http://127.0.0.1:11380/v1`, with the name of a model. Nadir finds the model, wakes it if it sleeps, and gives the answer.

| Port | Service |
|------|---------|
| `11800` | Pages of the app. From source: `8000` |
| `11380` | Nadir Gateway (`NADIR_GATEWAY_PORT`) |
| `11381` | MCP server, when it is on (`NADIR_MCP_PORT`) |
| `11382` | Link between Macs, only on a Mac that helps another one (`NADIR_LINK_PORT`) |
| `11400–11500` | The models, one port each. Only for Nadir |

## Kinds of models

| Kind | API |
|------|-------------------|
| **TEXT** | `POST /v1/chat/completions` |
| **MULTIMODAL** | `POST /v1/chat/completions` (vision, [translation](usage/translation-models.md)) |
| **EMBEDDING** | `POST /v1/embeddings` |
| **RERANKER** | `POST /v1/rerank` |
| **IMAGE** | `POST /v1/images/generations` |
| **TTS** | `POST /v1/audio/speech` ([supported models](usage/voice-models.md)) |
| **STT** | `POST /v1/audio/transcriptions` ([supported models](usage/voice-models.md)) |

## Quick links

| Topic | Page |
|-------|------|
| Install the Mac app | [Installation](installation.md) |
| Contribute, or run Nadir without the app | [From source](from-source.md) |
| Settings and environment variables | [Configuration](configuration.md) |
| The address of your apps, with examples | [Nadir Gateway](usage/nadir-gateway.md) |
| Many questions in one file, overnight | [Overnight jobs](usage/gateway-runbooks/batch.md) |
| Settings for your apps | [Integration recipes](usage/integration-recipes.md) |
| Manage and tune the models from Claude or Cursor (MCP) | [MCP server](usage/mcp.md) |
| Gateway security | [Nadir Gateway — Security](usage/nadir-gateway.md#security) |
| When a model starts, sleeps and stops | [Instance lifecycle](usage/instance-lifecycle.md) |
| Try the models | [Playground](usage/playground.md) |
| Give tools and skills to a model | [Tools and skills](usage/tools-and-skills.md) |
| One model under several names, each with its own instructions | [Specialized models](usage/specialized-models.md) |
| Conversations longer than the limit of a model | [Long conversations](usage/nadir-gateway.md#long-conversations) |
| Hide personal data and secrets before a model reads them | [Protection rules](usage/protection-rules.md) |
| Follow your models in Langfuse, Grafana, Phoenix or another tool | [Monitoring tools](usage/monitoring-tools.md) |
| A key for each person, and the models of each team | [People, groups and keys](usage/people-and-keys.md) |
| Who uses what, and how much | [Usage](usage/usage.md) |
| A price for each model, and a budget for each team | [Prices and budgets](usage/prices-and-budgets.md) |
| Use the models of several Macs at one address | [Several Macs](usage/several-macs.md) |
| Run a model that is too large for one Mac | [One model shared between several Macs](usage/several-macs.md#one-model-shared-between-several-macs) |
| Save and restore Nadir | [Backups](usage/backups.md) |
| Quality benchmarks | [Quality benchmarks](usage/quality-benchmarks.md) |
| Common issues | [Troubleshooting](troubleshooting.md) |
| Contribute | [Contributing](contributing.md) |

Source code: [github.com/assiadialeb/nadir-mlx](https://github.com/assiadialeb/nadir-mlx)
