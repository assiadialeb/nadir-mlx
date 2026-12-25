# Troubleshooting

Common operator issues on macOS.

## Port still in use after stop

The stop flow waits up to `MLX_STOP_PORT_RELEASE_TIMEOUT_SECONDS` (default **12**) for the kernel to release the port.

```bash
lsof -nP -iTCP:<PORT> -sTCP:LISTEN
kill -9 <PID>
```

The UI verifies port release before marking an instance as stopped. During a manual stop, the health watchdog pauses for that instance to avoid races with auto-restart.

## A model does not start

Open the model on the **Models** page: it shows the reason, the line of the log and what to do. See [When a model does not start](usage/model-checks.md#when-a-model-does-not-start).

A model that Discover shows as **Not supported** cannot be downloaded: see [the three levels of support](usage/model-catalog-mac-fit.md#support-levels).

## Gateway returns 404 / Not Found

| Symptom | Fix |
|---------|-----|
| `{"detail":"Not Found"}` on `/v1/chat/completions` | Restart gateway: `python manage.py run_gateway` |
| `404 model_not_found` | Check gateway alias in UI; `curl …/v1/models` |
| `400 unsupported_endpoint` | Use the route matching launch mode (embeddings vs chat, etc.) |

See [Nadir Gateway — Troubleshooting](usage/nadir-gateway.md#troubleshooting).

## Gateway returns 503

| Code | When | Action |
|------|------|--------|
| `model_unavailable` | `always_on` instance stopped or failed | Start server in UI; wait for **Running** |
| `model_waking_timeout` | `on_demand` cold start too slow | Increase `NADIR_GATEWAY_WAKE_TIMEOUT_SECONDS` and client timeout |
| Immediate 503 on stopped alias | Wrong lifecycle | Set `on_demand` if you expect wake-on-request |

See [Instance lifecycle](usage/instance-lifecycle.md).

## Gateway returns 400 / 403 / 415

| HTTP | When | Action |
|------|------|--------|
| 400 | Invalid `Host` | Use `localhost` / `127.0.0.1`, or add the host to `NADIR_GATEWAY_ALLOWED_HOSTS` |
| 403 | Browser `Origin` not allowlisted | Add the page origin to `NADIR_GATEWAY_CORS_ORIGINS` |
| 415 | Non-JSON `Content-Type` on a JSON route | Send `Content-Type: application/json` |
| Startup error on LAN bind | Missing API key | Set `NADIR_GATEWAY_API_KEY` or bind to `127.0.0.1` |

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

Nothing to clean: Nadir keeps each log of a model, and the log of the Mac app, around 10 MB at most. Above that, only the most recent lines are kept (about 5 MB). The check runs every 30 seconds under `manage.py serve` and in the Mac app.

## Model download stuck

Check `./logs/` and the Downloads section on the dashboard. Incomplete folders in `./models/` are detected automatically on restart.

## Reranker fails to load

- `jina-reranker-v3-mlx` style models → need separate `projector.safetensors`
- `JinaForRanking` mxfp4 models → handled by `reranker_server.py` (projector from bundled weights)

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
| This voice model has no voice of its own | It copies the voice of a recording, as Chatterbox does. Nadir does not do this. |
| … run the code … | The files of the model ask for their own code. Nadir never runs it for a voice or transcription model. |
| Nadir cannot load this model | A file may be missing. Nadir does not download it by itself. |

See [Voice and transcription models](usage/voice-models.md).

## Batch jobs (`/v1/batches`)

| Symptom | Action |
|---------|--------|
| Job stays `validating` | Ensure `run_gateway` / `serve` is running and `NADIR_GATEWAY_BATCH_WORKER_ENABLED=true`, or run `python manage.py process_gateway_batches` |
| Job `failed` — input missing | Re-upload JSONL; do not delete the input file while another batch still references the same `input_file_id` |
| Job stuck `in_progress` after gateway killed | Restart gateway (first worker cycle marks orphans `failed`) or `process_gateway_batches --reconcile-stale` |
| Slow under load | Batch shares the global GPU cap; interactive traffic wins. Tune `NADIR_GATEWAY_MAX_CONCURRENT_GLOBAL` / `NADIR_GATEWAY_BATCH_MAX_SHARE` |

See [Nadir Gateway — Local batch jobs](usage/nadir-gateway.md#local-batch-jobs-openai-compatible).

## Quality benchmark failures

- **The public tests were skipped**: only in an old installation from source. Run `pip install -r requirements.txt` again
- The first test needs the internet, to download the questions
- Ensure the target instance stays **Running** for the full job
- See [Quality benchmarks](usage/quality-benchmarks.md)

## Django / database

| Symptom | Check |
|---------|-------|
| `No module named 'django'` | `pip install -r requirements.txt` |
| PostgreSQL connection refused | `NADIR_DB_*` values; server running on configured port |
| CSRF error in production | `DJANGO_CSRF_TRUSTED_ORIGINS` with full URL |
| Missing logo / broken UI icons | `DJANGO_DEBUG` defaults to `false`; run `python manage.py serve` (collectstatic) or `python manage.py collectstatic --noinput`. Prefer `serve` over bare `runserver` after a fresh clone. |

## Getting help

Open an issue on [GitHub](https://github.com/assiadialeb/nadir-mlx/issues) with logs from `./logs/`, gateway response body, and launch mode.
