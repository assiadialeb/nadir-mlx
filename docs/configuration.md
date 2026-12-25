# Configuration

No configuration file is needed: Nadir starts with good defaults, and the **Settings** page changes the values that belong to the user.

## The `.env` file { #the-env-file }

A few settings are not in the page: they are the names in capitals of this documentation, such as `NADIR_BATCH_RETENTION_DAYS`. To change one with the Mac app:

1. In the Finder, **Go > Go to Folder…**, paste `~/Library/Application Support/Nadir` and press Return.
2. Open the file `.env` with a text editor, or create it. The Finder hides it: press **Cmd + Shift + .** to see it.
3. Write one setting for each line, for example `NADIR_BATCH_RETENTION_DAYS=7`.
4. Quit Nadir, and open it again.

With an [installation from source](from-source.md), this file is at the root of the project: see `.env.example`.

## Settings page

For administrators (staff users). It covers the gateway API key, the models folder, the Hugging Face key, network access, memory to keep free, idle models, the [check of new models](usage/model-checks.md), simultaneous requests, image retention, fastest downloads, ports, the MCP server and the [monitoring tool](usage/monitoring-tools.md).

- **Priority:** the environment, then `.env`, then the Settings page, then the default. A value set in the environment or `.env` is shown as locked, with its origin.
- **Storage:** `data/settings.json` (mode 600). API keys are in the macOS Keychain, under "Nadir MLX", never in this file. On a system without a Keychain, set them in `.env`.
- **When it applies:** a new API key applies to the next request. The other settings apply after a restart, which the page offers. Models keep running.
- **Network access:** the gateway cannot be opened to the network without an API key. If the Keychain cannot be read, requests are refused.

## Theme

The menu at the bottom of the sidebar offers **Light**, **Dark** and **System** (the default, which follows macOS). The choice is stored in the browser, so each browser has its own; the desktop app keeps one too, and its window follows.

## Models folder

| Installation | Folder |
|---|---|
| The Mac app, or a new installation from source | `~/Nadir/Models` |
| An installation from source that already had models | `models/` in the project |
| Chosen by the user | Settings page, or `NADIR_MODELS_DIR` in the environment or `.env` |

- **Changing it:** the Settings page moves the installed models or leaves them. Running models are stopped, then Nadir restarts and always-on models start again.
- **Moving to another disk:** everything is copied and checked before the former copy is deleted. If the move is interrupted, start it again with the same folder.
- **Unplugged disk:** Nadir starts and says so. Models, servers and downloads keep their records, no folder is created in its place, and always-on models start when the disk is back.
- **Permissions:** for the desktop app, macOS may ask to allow access to an external disk or to Documents. It can be changed in System Settings > Privacy & Security > Files and Folders.

## Hugging Face key

Most models need no account. Some ask you to accept conditions first, and others are private: Nadir then needs a key.

1. On huggingface.co, open the page of the model and accept its conditions.
2. In your account, under **Settings > Access Tokens**, create a key of type **Read**.
3. In Nadir, open **Settings > Models and memory > Hugging Face key**, and paste it.

- **Storage:** in the macOS Keychain, under "Nadir MLX". Nadir never shows it again, and sends it only to Hugging Face.
- **Without the page:** `HF_TOKEN` in the environment or `.env` wins over the saved key. Without either, Nadir uses the sign-in of the `hf auth login` command, if there is one.
- **Search:** it uses the key too, when there is one.
- **Fastest downloads:** in **Settings > Advanced**, or `HF_XET_HIGH_PERFORMANCE=1`. A download then uses all the network and more of the Mac. It is off by default, and applies after a restart. It replaces `hf-transfer`, which Hugging Face no longer uses.

## Monitoring tool

Choose the tool in **Settings > Other tools**: see [Monitoring tools](usage/monitoring-tools.md). The choice is in `data/monitoring.json`, the names that send their texts in `data/monitoring-texts.json`, and the keys in the Keychain.

| Variable | Default | Description |
|----------|---------|-------------|
| `NADIR_MONITORING_KEYS` | — | Keys of the tool, in place of those of the page. For Langfuse: the public key, `:`, then the secret key |

## Pages and accounts (Django) { #django }

Mostly for an installation from source: the Mac app chooses these values itself.

| Variable | Default | Required | Description |
|----------|---------|----------|-------------|
| `DJANGO_SECRET_KEY` | auto `data/django_secret_key` | Production | Secret key; generated on first run if unset (mode 600) |
| `DJANGO_DEBUG` | `false` | No | Set `true` only for local development |
| `DJANGO_ALLOWED_HOSTS` | `127.0.0.1,localhost` | Production | Comma-separated hostnames |
| `DJANGO_CSRF_TRUSTED_ORIGINS` | — | When `DEBUG=false` | Full URLs with scheme and port |
| `DJANGO_HTTP_PORT` | `8000` from source, `11800` with the Mac app | No | Port of the pages |

## Database

SQLite is used when no PostgreSQL host is configured. It is enough for one Mac: a model is the limit long before the database.

Nadir uses SQLite's WAL journal, so the interface stays responsive while the gateway writes. Two files, `db.sqlite3-wal` and `db.sqlite3-shm`, can appear next to `db.sqlite3`. They are part of the database: do not delete them, and do not copy `db.sqlite3` alone while Nadir runs. [Backups](usage/backups.md) saves everything on a schedule. To copy only the database, even while Nadir runs:

```bash
sqlite3 db.sqlite3 ".backup 'nadir-backup.sqlite3'"
```

Keep the database on a local disk: the WAL journal does not work on a network share.

| Variable | Default | Description |
|----------|---------|-------------|
| `NADIR_DATABASE_URL` | — | Optional single URL (`postgresql://...`) |
| `NADIR_DB_HOST` | — | When set, enables PostgreSQL |
| `NADIR_DB_PORT` | `5432` | PostgreSQL port |
| `NADIR_DB_NAME` | `nadir_db` | Database name |
| `NADIR_DB_USER` | `nadir_user` | Application user |
| `NADIR_DB_PASSWORD` | — | Database password |

## Inference instances

| Variable | Default | Description |
|----------|---------|-------------|
| `MLX_DEFAULT_SERVER_HOST` | `127.0.0.1` | Bind address for MLX backends |
| `MLX_HEALTH_INTERVAL_SECONDS` | `30` | Time between two full checks of the models. An engine that ended is seen in about 2 seconds |
| `MLX_RESTART_BACKOFF_SECONDS` | `30` | Wait after a restart that failed. It doubles each time, up to 10 minutes |
| `MLX_INSTANCE_WATCHDOG_ENABLED` | `true` | Auto-restart crashed instances |
| `MLX_INSTANCE_STARTUP_RECONCILE_ENABLED` | `true` | Restore `always_on` instances after process/host restart |
| `MLX_STOP_PORT_RELEASE_TIMEOUT_SECONDS` | `12` | Max wait for port release after stop |
| `MLX_INSTANCE_READY_TIMEOUT_SECONDS` | `300` | Max wait for `/health` after spawn before the start is marked `FAILED` |
| `NADIR_HOME` | folder of the code | Absolute path of the folder where Nadir writes: `.env`, database, `data`, `logs`, static files. Set it in the environment, not in `.env`. |
| `NADIR_RUNTIME_STATE_DIR` | `data/runtime` | Cross-process slot locks and route-cache generation stamp (share it between UI, gateway and MCP) |
| `MLX_DISABLE_INSTANCE_WATCHDOG` | — | Set `1` to disable watchdog (tests) |

## Nadir Gateway

| Variable | Default | Description |
|----------|---------|-------------|
| `NADIR_GATEWAY_HOST` | `127.0.0.1` | Gateway bind address |
| `NADIR_GATEWAY_PORT` | `11380` | Must stay **outside** `11400–11500` |
| `NADIR_LINK_PORT` | `11382` | Port of the link between [several Macs](usage/several-macs.md). Only a Mac that helps another one listens |
| `NADIR_GATEWAY_PROXY_TIMEOUT_SECONDS` | `300` | Upstream proxy timeout |
| `NADIR_GATEWAY_MAX_CONCURRENT_UPSTREAM` | `16` | Max parallel upstream requests per instance (`0` = unlimited) |
| `NADIR_GATEWAY_MAX_CONCURRENT_GLOBAL` | `8` | Max parallel upstream requests across all instances (`0` = unlimited). Default 8 keeps interactive priority meaningful on 48 GB / M4 Max class Macs (raise for single-model throughput) |
| `NADIR_GATEWAY_BATCH_MAX_SHARE` | `0.5` | Max fraction of the **global** concurrency pool for `X-Nadir-Priority: batch` (per-instance caps are not batch-limited separately) |
| `NADIR_GATEWAY_QUEUE_TIMEOUT_SECONDS` | `300` | Max wait in gateway queue |
| `NADIR_GATEWAY_ROUTE_CACHE_TTL_SECONDS` | `20` | Alias / models cache TTL |
| `NADIR_GATEWAY_WAKE_TIMEOUT_SECONDS` | `300` | Max wait for `on_demand` wake + health |
| `NADIR_GATEWAY_WAKE_POLL_INTERVAL_SECONDS` | `1` | Health poll during wake |
| `NADIR_GATEWAY_ACTIVITY_HEARTBEAT_SECONDS` | `15` | Mid-request `last_used_at` refresh during long JSON calls and SSE (incl. prefill) |
| `NADIR_IDLE_OFFLOAD_ENABLED` | `true` | Stop idle `on_demand` instances |
| `NADIR_IDLE_CHECK_INTERVAL_SECONDS` | `60` | Idle watcher interval |
| `NADIR_LRU_EVICTION_ENABLED` | `true` | Evict LRU `on_demand` instances before a load when memory is tight |
| `NADIR_LRU_EVICTION_GRACE_SECONDS` | `60` | Min idle age before LRU eviction; floored to `2 ×` activity heartbeat |
| `NADIR_MEMORY_RESERVE_GB` | `4` | Keep this much free memory (GiB) when evaluating LRU eviction |
| `NADIR_MEMORY_PLANNING_CONTEXT_TOKENS` | `8192` | Context length assumed resident when sizing KV for eviction (capped by `max_kv_size` / model max) |
| `NADIR_MEMORY_PLANNING_PROMPT_PREFIX_TOKENS` | `4096` | Assumed shared-prefix length per prompt-cache entry when `prompt_cache_bytes` is unset |
| `NADIR_MEMORY_PLANNING_PROMPT_CACHE_ENTRIES` | `1` | Prompt-cache slots reserved at load (cold cache is empty; full LRU grows with use) |
| `NADIR_MEMORY_PLANNING_PARALLEL_SEQUENCES` | `2` | Concurrent sequences assumed for KV sizing (`min` with decode/gateway caps) |
| `NADIR_GATEWAY_PUBLIC_BASE_URL` | `http://127.0.0.1:11380` | Base URL for generated image links |
| `NADIR_GATEWAY_API_KEY` | — | Required when binding outside loopback; `Authorization: Bearer` or `X-API-Key` |
| `NADIR_INFERENCE_API_KEY` | — | Optional auth for Nadir workers (image/stt/embedding/tts); gateway injects it upstream. mlx-lm/mlx-vlm remain loopback-only. |
| `NADIR_GATEWAY_CORS_ORIGINS` | — | Allowed browser `Origin` values; empty rejects any `Origin` (CLI/SDK without Origin still work) |
| `NADIR_GATEWAY_ALLOWED_HOSTS` | — | Extra `Host` values for TrustedHostMiddleware (beyond localhost / 127.0.0.1 / `[::1]` / `host.docker.internal`) |
| `NADIR_GATEWAY_MAX_BODY_MB` | `50` | Reject requests whose `Content-Length` exceeds this size |
| `NADIR_GATEWAY_TELEMETRY_ENABLED` | `true` | Per-request TTFT / prefill / prompt-cache metrics (logs + Activity page) |
| `NADIR_GATEWAY_TELEMETRY_FORCE_USAGE` | `true` | Force upstream usage for cache counts; strip usage-only SSE when client did not opt in |
| `NADIR_GATEWAY_TELEMETRY_RETAIN` | `100` | Max recent timing rows in the local DB |

Per-instance overrides (lifecycle, idle minutes, concurrency) are set in **server config** in the UI. See [Server config reference](usage/server-config-reference.md).

## OpenAI batch API (gateway)

See [Overnight jobs](usage/gateway-runbooks/batch.md).

| Variable | Default | Description |
|----------|---------|-------------|
| `NADIR_GATEWAY_BATCH_WORKER_ENABLED` | `true` | Run the batch jobs in the background |
| `NADIR_GATEWAY_BATCH_POLL_SECONDS` | `15` | Poll interval for `validating` jobs |
| `NADIR_BATCH_RETENTION_DAYS` | `30` | Purge terminal jobs; delete blobs only when unreferenced |
| `NADIR_BATCH_LINE_TIMEOUT_SECONDS` | `600` | Per-line timeout when the worker calls `/v1/chat/completions` |
| `NADIR_BATCH_FILE_MAX_MB` | `200` | Max streamed upload size for `POST /v1/files` |
| `NADIR_BATCH_FILES_DIR` | `data/batch_files` | On-disk blob store for batch input/output |

## Nadir MCP

| Variable | Default | Description |
|----------|---------|-------------|
| `NADIR_SERVE_WITH_MCP` | `false` | Start the MCP server with Nadir. Also in **Settings > Advanced** |
| `NADIR_MCP_HOST` | `127.0.0.1` | Address of the MCP server |
| `NADIR_MCP_PORT` | `11381` | Port of the MCP server |
| `NADIR_MCP_CAN_CHANGE_OPTIONS` | `false` | Let the assistant change the options of the models |
| `NADIR_MCP_PATH` | `/mcp` | URL path (Streamable HTTP) |
| `NADIR_MCP_API_KEY` | — | Auth for MCP; falls back to `NADIR_GATEWAY_API_KEY` |
| `NADIR_MCP_ENABLED` | `false` | From source only: see [MCP on the port of the pages](from-source.md#mcp-on-the-port-of-the-pages) |
| `NADIR_MCP_ALLOWED_HOSTS` | — | Extra Host values (loopback always allowed) |
| `NADIR_MCP_CORS_ORIGINS` | — | Allowed browser Origins; empty rejects any `Origin` |

See [MCP server](usage/mcp.md).

## Benchmarks & images

| Variable | Default | Description |
|----------|---------|-------------|
| `NADIR_BENCHMARK_ENDPOINT_ENABLED` | `false` | Allow remote benchmark targets (anti-SSRF) |
| `NADIR_BENCHMARK_ENDPOINT_ALLOWED_HOSTS` | — | Host allowlist when enabled |
| `IMAGE_OUTPUT_TTL_SECONDS` | `3600` | TTL for gateway-served generated images |

## Server config (UI / JSON)

Advanced options per instance (thinking mode, tool parser, lifecycle) are documented in [Server config reference](usage/server-config-reference.md).

## Related

- [Installation](installation.md)
- [Nadir Gateway](usage/nadir-gateway.md)
- [Instance lifecycle](usage/instance-lifecycle.md)
