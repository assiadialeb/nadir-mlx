# Troubleshooting

For the Mac app. If you installed Nadir from its source code, see also [From source](from-source.md#if-it-does-not-work).

## Port still in use after stop

Nadir waits up to 12 seconds for the port of a model to be free, and only then shows the model as stopped. If it still fails, see in the Terminal which program uses the port, for example 11400:

```bash
lsof -nP -iTCP:11400 -sTCP:LISTEN
```

If it is another app, quit it. If it is Python, quit Nadir and open it again.

## A model does not start

Open the model on the **Models** page: it shows the reason, the line of the log and what to do. See [When a model does not start](usage/model-checks.md#when-a-model-does-not-start).

A model that Discover shows as **Not supported** cannot be downloaded: see [the three levels of support](usage/model-catalog-mac-fit.md#support-levels).

## Gateway returns 404 / Not Found

| Symptom | Fix |
|---------|-----|
| `{"detail":"Not Found"}` on `/v1/chat/completions` | Check the address, which ends with `/v1`. If it is right, quit Nadir and open it again |
| `404 model_not_found` | Check the name on the **Models** page: it is the **Name in your apps** |
| `400 unsupported_endpoint` | Use the route matching launch mode (embeddings vs chat, etc.) |

See [Nadir Gateway — Troubleshooting](usage/nadir-gateway.md#troubleshooting).

## Gateway returns 503

| Code | When | Action |
|------|------|--------|
| `model_unavailable` | `always_on` instance stopped or failed | Start it on the **Models** page, and wait for **Running** |
| `model_waking_timeout` | `on_demand` cold start too slow | Increase `NADIR_GATEWAY_WAKE_TIMEOUT_SECONDS` and client timeout |
| Immediate 503 on stopped alias | Wrong lifecycle | Set `on_demand` if you expect wake-on-request |

See [Instance lifecycle](usage/instance-lifecycle.md).

## Gateway returns 400 / 403 / 415

| HTTP | When | Action |
|------|------|--------|
| 400 | Invalid `Host` | Use `localhost` / `127.0.0.1`, or add the host to `NADIR_GATEWAY_ALLOWED_HOSTS` |
| 403 | Browser `Origin` not allowlisted | Add the page origin to `NADIR_GATEWAY_CORS_ORIGINS` |
| 415 | Non-JSON `Content-Type` on a JSON route | Send `Content-Type: application/json` |
| Startup error on LAN bind | Missing API key | Create a key in **Settings**, or let only this Mac in |

See [Nadir Gateway — Security](usage/nadir-gateway.md#security).

## A linked Mac does not answer

Open **Macs** on the main Mac: it shows the state of each one. Then check, in this order:

| Check | Where |
|-------|-------|
| The other Mac is awake, and Nadir is open there | On the other Mac |
| Both Macs are on the same network. A VPN can hide them from each other | The network of each Mac |
| macOS lets Nadir find the devices of your local network | On both Macs: **System Settings > Privacy & Security > Local Network** |
| The firewall accepts incoming connections for Nadir | On the other Mac: **System Settings > Network > Firewall** |
| Both versions of Nadir work together | The page says which Mac to update |

A new address is found without any action, in less than a minute. See [Several Macs](usage/several-macs.md#when-a-mac-stops).

## Size of the logs

Nothing to clean: Nadir keeps each log of a model, and the log of the Mac app, around 10 MB at most. Above that, only the most recent lines are kept (about 5 MB). The check runs every 30 seconds.

## Model download stuck

Open **Discover**: it shows the downloads, and the reason when one fails. A download that Nadir could not finish is found again at the next start.

## Reranker fails to load

Nadir ranks with Qwen3-Reranker (text) and Jina v3 (`JinaForRanking`) models only.

See [Reranker runbook](usage/gateway-runbooks/reranker.md).

## STT: ffmpeg or format errors

WAV and MP3 work in memory. M4A, FLAC, OGG, Opus, and WebM require **ffmpeg** on the host:

```bash
brew install ffmpeg
```

`/v1/audio/translations` is Whisper-only — any other STT alias returns **400**. Use `POST /v1/audio/transcriptions` for the others.

## A voice or transcription model does not start

Nadir says why when you press **Start**, or in the logs of the model:

| Message | Meaning |
|---------|---------|
| This voice model has no voice of its own | It copies the voice of a recording. Nadir does not do this. A Chatterbox model with the file `conds.safetensors` has a voice, and can speak. |
| … run the code … | The files of the model ask for their own code. Nadir never runs it for a voice or transcription model. |
| Nadir cannot load this model | A file may be missing. Nadir does not download it by itself. |

See [Voice and transcription models](usage/voice-models.md).

## Batch jobs (`/v1/batches`)

See [Overnight jobs](usage/gateway-runbooks/batch.md#if-it-does-not-work).

## Quality benchmark failures

- The first test needs the internet, to download the questions
- Ensure the target instance stays **Running** for the full job
- See [Quality benchmarks](usage/quality-benchmarks.md)

## Getting help

Open an issue on [GitHub](https://github.com/assiadialeb/nadir-mlx/issues) with what you did, the message that you saw, the version of Nadir, and the kind of the model. The logs are in **Activity**, and in `~/Library/Application Support/Nadir/logs`. Read them before you send them: remove what is private.
