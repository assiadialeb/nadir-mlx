# Instance lifecycle — wake on demand & idle offload

Operator guide for Ollama-like **sleep / wake** behaviour on Nadir MLX.

!!! note "Prerequisite"
    Nadir Gateway (`:11380`) must be running. See [nadir-gateway.md](nadir-gateway.md).

## Concepts

| Term | Meaning |
|------|---------|
| **always_on** | Instance stays running until manually stopped; restored after host/app reboot (default) |
| **on_demand** | Instance may be **stopped** when idle; gateway **wakes** it on first request |
| **manual** | Never auto-started on boot and never gateway-woken — start/stop only from the Models page (large models) |
| **Idle offload** | Background watcher stops `on_demand` instances after **per-instance** `idle_minutes` without traffic |
| **Pinned** | Never selected as an LRU victim under memory pressure (idle offload still applies when `on_demand`) |
| **Warmup** | After load/wake, a 1-token generation pays Metal shader compile before the first user request |
| **Speculative wake** | Optional background wake on `GET /v1/models/{id}` or Ollama `/api/show` |
| **Memory** | For the largest models: all in memory, or a part on the disk. See [Memory: speed or room](#memory-speed-or-room) |
| **LRU eviction** | Before starting a model, stop least-recently-used unpinned `on_demand` instances if free memory is below the pending footprint (+ reserve) |
| **Eviction grace** | Instances touched within the grace window are not evictable (default 60s, at least `2 ×` activity heartbeat) |
| **Activity heartbeat** | Gateway refreshes `last_used_at` ~every 15s during long JSON calls and SSE streams (including prefill waits) |
| **Startup reconcile** | On app boot, `always_on` instances left `STOPPED`/`FAILED` (e.g. after host reboot) are restarted |
| **Cold start** | Time to load weights (+ optional warmup) after wake; surfaced as wake latency marked **cold** on the Activity page |
| **Desired state** | Persisted intent (`running` / `stopped`) separate from the observed `status`; automatic actors never override `stopped` |
| **Slot lock** | Cross-process exclusive lock per port serializing every start / stop / restart |

## Per-instance configuration

Set in the instance **server config** (UI advanced / ops section):

| Key | Values | Default |
|-----|--------|---------|
| `lifecycle_mode` | `always_on`, `on_demand`, `manual` | `always_on` |
| `idle_minutes` | 5–1440 | `30` |
| `pinned` | bool | `false` |
| `warmup_on_load` | bool | `true` |
| `speculative_wake` | bool | `false` |

Recommendations:

- Primary chat model → `always_on` (optionally `pinned` if you also keep secondary `on_demand` models)
- Large / rarely used chat weights → `manual` (no boot restore, no wake — start from UI when needed)
- Frequently used secondary chat → `on_demand` + `pinned` + shorter `idle_minutes` (survives LRU, still sleeps)
- Rare TTS / STT / image → `on_demand` with `idle_minutes` 15–60
- Enable `speculative_wake` when clients probe `/v1/models/{id}` or Ollama `/api/show` before the first completion. Probes on a running instance do not count as activity, so clients polling model metadata never keep a model loaded

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NADIR_GATEWAY_WAKE_TIMEOUT_SECONDS` | `300` | Max wait for instance to become RUNNING after wake |
| `NADIR_IDLE_OFFLOAD_ENABLED` | `true` | Global switch for idle watcher |
| `NADIR_IDLE_CHECK_INTERVAL_SECONDS` | `60` | How often idle candidates are evaluated |
| `NADIR_LRU_EVICTION_ENABLED` | `true` | Evict LRU `on_demand` instances under memory pressure before load |
| `NADIR_LRU_EVICTION_GRACE_SECONDS` | `60` | Min idle age before LRU eviction; floored to `2 ×` heartbeat |
| `NADIR_GATEWAY_ACTIVITY_HEARTBEAT_SECONDS` | `15` | Refresh `last_used_at` during long requests / streams |
| `NADIR_MEMORY_RESERVE_GB` | `4` | Free-memory headroom (GiB) kept when deciding to evict |
| `NADIR_MEMORY_PLANNING_CONTEXT_TOKENS` | `8192` | Tokens of KV assumed resident when estimating footprint before load |
| `NADIR_MEMORY_PLANNING_PROMPT_PREFIX_TOKENS` | `4096` | Tokens per prompt-cache entry when no `prompt_cache_bytes` cap is set |
| `MLX_INSTANCE_STARTUP_RECONCILE_ENABLED` | `true` | Restore `always_on` instances after process/host restart |
| `MLX_INSTANCE_READY_TIMEOUT_SECONDS` | `300` | Max wait for `/health` after spawn before the start is marked `FAILED` |
| `NADIR_RUNTIME_STATE_DIR` | `data/runtime` | Slot lock files and route-cache generation stamp shared by UI, gateway and MCP |

!!! note "LRU victims"
    Only **unpinned** `lifecycle_mode=on_demand` instances are LRU candidates. `always_on` and `ops.pinned=true` are never stopped for memory headroom.

!!! note "Memory footprint (MLX-127)"
    Before loading a model, Nadir estimates **weights** (on-disk × 1.15) **+ active KV** (layer-aware: full / sliding-window / shared KV / linear-attention state, × `min(decode_concurrency, gateway caps, NADIR_MEMORY_PLANNING_PARALLEL_SEQUENCES)`) **+ a small prompt-cache budget** (explicit `prompt_cache_bytes`, otherwise `min(prompt_cache_size, NADIR_MEMORY_PLANNING_PROMPT_CACHE_ENTRIES)` × assumed prefix KV — cold loads do not reserve the full LRU; multimodal models: the whole limit of their cache). That total is compared to free unified memory minus `NADIR_MEMORY_RESERVE_GB`.

!!! note "A model that does not fit"
    When the files of a chat model are larger than the free memory, even after the models that nobody uses stopped, Nadir does not start it. The page says how much is missing and which models to turn off. When only the room for long conversations is short, the model starts, and the log of Nadir warns you.

!!! note "Memory that macOS lets the models use"
    macOS limits the memory that all the models can use together. The share depends on the Mac: Nadir reads the real value, and shows it in **Settings → Models and memory**. Before you start a model that would pass this limit with those already running, Nadir warns you. You can still start it, because the sizes are estimates. A model that wakes up for an application is not stopped: the warning goes to the log of Nadir.

!!! warning "Advanced: `iogpu.wired_limit_mb`"
    This setting of the Mac changes the limit. Nadir reads it and never changes it: a value too high can block macOS. When it is not 0, the Settings page says so. A change is seen at once there and before a start, and within five minutes in Discover.

    To read it, `0` being the default of macOS:

    ```bash
    sysctl iogpu.wired_limit_mb
    ```

    To go back to the default of macOS:

    ```bash
    sudo sysctl iogpu.wired_limit_mb=0
    ```

    Without a program that sets it again at startup, it also goes back to the default when the Mac restarts.

!!! tip "Long generations stay protected"
    `last_used_at` is updated at request start, on a mid-request heartbeat (JSON background task and SSE, including mlx-lm prefill before the first token), and at request/stream end. That keeps active instances outside the eviction grace and idle-offload windows without a multi-minute lockout after every call. Heartbeat failures are best-effort (logged, never abort inference).

## Start / stop coordination

Three processes act on instances: the pages of Nadir, the gateway (wake, idle offload, LRU eviction, watchdog, startup reconcile) and the MCP server. They coordinate through two mechanisms ([ADR 009](https://github.com/assiadialeb/nadir-mlx/blob/main/adr/009-instance-slot-lock-desired-state.md)).

**Slot lock.** Every start, stop, restart, edit and delete holds an exclusive `flock` on `NADIR_RUNTIME_STATE_DIR/locks/port-<port>.lock`. The kernel releases it if the holder dies, so a crash never leaves a slot stuck. User-facing actions wait up to 2 s for the slot (so sub-millisecond health probes never reject them), then fail with *"A start or stop is already in progress"*; background actors (idle offload, eviction, watchdog, reconcile) skip the slot and retry on their next cycle. A gateway wake waits at most `NADIR_GATEWAY_WAKE_TIMEOUT_SECONDS` for the slot. Editing the port locks both the current and the target port.

**Desired state.** `InferenceInstance.desired_state` records intent:

| Actor | Sets `desired_state` |
|-------|----------------------|
| UI / MCP **Start**, gateway wake | `running` |
| UI / MCP **Stop**, idle offload, LRU eviction | `stopped` |
| Watchdog auto-restart, startup reconcile | never changed — they only act when it is `running` |

An unexpected exit of an `always_on` instance whose intent is `running` becomes `FAILED` (watchdog restarts it if `auto_restart` is enabled). Any other unexpected exit becomes `STOPPED` with intent `stopped`.

**Start sequence.** The UI returns immediately with an info toast; the launch runs in a worker thread that keeps the slot lock:

1. Row reserved as **Loading** (validation errors surface synchronously).
2. Process spawned; the row stays **Loading** until `/health` answers (timeout `MLX_INSTANCE_READY_TIMEOUT_SECONDS`).
3. Warmup generation (`warmup_on_load`), recorded as activity so idle offload does not fire right after load. Only a real answer counts. Otherwise the reason is written in the log of Nadir, and the start goes on.
4. Row marked **Running**.

The Models page refreshes itself every few seconds while a row is **Starting…** or **Working…** (slot locked by another process), unless a modal is open or a form was edited.

**Stop during start.** Clicking Stop while a start is in flight records `desired_state=stopped` and shows *"Stop queued"*; the starter checks the intent between health polls and after warmup, then stops the process instead of marking it Running. If the stop could not be applied immediately for any other reason, the watchdog stops every `LOADING`/`RUNNING` row whose intent is `stopped` on its next cycle (`INSTANCE_HEALTH_CHECK_INTERVAL_SECONDS`).

!!! note "Upgrade from versions without `desired_state`"
    Migration `0015` seeds `desired_state` from the status at upgrade time: `RUNNING`/`LOADING` rows become `running`, every other row (including `FAILED` `always_on` instances) becomes `stopped`. Those instances are no longer restored at boot nor auto-restarted until they are started once from the Models page.

**PID identity.** Stored PIDs are trusted only when `ps` shows an `orchestrator.*` launcher bound to `--port <port>`. A recycled PID or a foreign program listening on the port is never signalled; the start fails with *"Port N is already in use by another program"* instead.

!!! warning "Shared runtime directory"
    When UI, gateway and MCP run in separate containers, mount the same `NADIR_RUNTIME_STATE_DIR` volume in all of them; otherwise the slot locks do not coordinate across processes.

## Host / process restart

After a host reboot or Nadir process restart:

1. Health reconcile marks orphan `RUNNING` rows (dead or recycled PIDs) as `STOPPED`/`FAILED`. Benchmarks left `RUNNING` by the dead process are marked `FAILED` (*Interrupted*).
2. **Startup reconcile** restarts every **`always_on`** instance in `STOPPED`/`FAILED` whose `desired_state` is `running` — a model stopped by the operator stays stopped across reboots.
3. **`on_demand`** instances stay stopped until the next gateway request (wake-on-request).
4. **`manual`** instances stay stopped until started from the Models page (no boot restore, no gateway wake).

This is independent of `ops.auto_restart` (runtime crash recovery while the app stays up). Disable with `MLX_INSTANCE_STARTUP_RECONCILE_ENABLED=false` if needed.

## Request flow

```mermaid
sequenceDiagram
    participant Client as Client
    participant GW as Nadir Gateway :11380
    participant LC as lifecycle_services
    participant SM as server_manager
    participant MLX as Instance :114xx

    Client->>GW: POST /v1/chat/completions model=alias
    GW->>LC: ensure_instance_ready(alias)
    alt STOPPED and on_demand
        LC->>SM: start_instance
        SM->>MLX: spawn process
        LC->>LC: wait health (singleflight)
    end
    LC-->>GW: GatewayTarget
    GW->>MLX: proxy request
    MLX-->>GW: response / stream
    GW-->>Client: response / stream
```

## Client timeouts

For **`on_demand`** instances, set client request timeouts ≥ `NADIR_GATEWAY_WAKE_TIMEOUT_SECONDS` (default 300s). Large VLMs may need 180–300s on first request after sleep.

Clients only need the **gateway alias** in `model` and `api_base` `http://<host>:11380/v1` — no per-instance port.

## Gateway errors

| HTTP | Code | When |
|------|------|------|
| 503 | `model_waking` | Wake in progress (rare if connection is held) |
| 503 | `model_waking_timeout` | Wake exceeded timeout |
| 503 | `model_unavailable` | `always_on` but stopped, or FAILED |

## Verification

1. Create instance with `lifecycle_mode: on_demand`, stop it from UI → status **Stopped**.
2. `curl` chat completion via gateway with `model: <alias>` → succeeds after cold start.
3. Wait `idle_minutes` + one check interval → instance returns **Stopped**, RAM freed.
4. `GET /v1/models` lists alias with `nadir.status` / `nadir.lifecycle_mode` extensions.

## Troubleshooting

| Symptom | Check |
|---------|--------|
| Immediate 503 on stopped alias | `lifecycle_mode` still `always_on` |
| Timeout on first request | Increase client timeout and `NADIR_GATEWAY_WAKE_TIMEOUT_SECONDS` |
| Instance never sleeps | Traffic still hitting instance port directly (bypass gateway) |
| Instance sleeps / is LRU-evicted during long stream or prefill | Confirm activity heartbeat is enabled; set `NADIR_LRU_EVICTION_GRACE_SECONDS` ≥ `2 ×` `NADIR_GATEWAY_ACTIVITY_HEARTBEAT_SECONDS` |
| `always_on` still down after reboot | Confirm `MLX_INSTANCE_STARTUP_RECONCILE_ENABLED`; check logs for `Startup reconcile`. Instances stopped by the operator stay stopped (`desired_state=stopped`) — start them once from the UI |
| *"A start or stop is already in progress"* | Another process holds the slot lock; wait for the Loading row to settle |
| **Did not start** | Open the model: the page shows the reason and what to do. See [When a model does not start](model-checks.md#when-a-model-does-not-start) |
| Row stuck **Loading** | Check the instance log; the start fails after `MLX_INSTANCE_READY_TIMEOUT_SECONDS` |
| **LAN-exposed · no auth** badge | `host` is not loopback; set `127.0.0.1` and reach the model through the gateway |

## Related

- [Coverage matrix](nadir-gateway-coverage-matrix.md)
- [Nadir Gateway](nadir-gateway.md)

## Replace the model behind a name

When a better model comes out, change the real model and keep everything else: in **Models**, select the model, then **Replace the model…**. Your apps keep the same names and the same keys.

1. Download the new model first. Nadir only offers the models of the same kind: chat for chat, voice for voice.
2. Compare. The page shows what stays, what changes, and what the new model can no longer do.
3. **Replace**. When the memory holds both models, the former one answers until the new one is ready, and finishes its requests. Otherwise the page says before the change that the names will not answer for a moment.

| Stays | Set again for the new model |
|---|---|
| Names, specialized models, protection rules | Engine, reasoning, fast generation (MTP) |
| Keys, groups, prices, budgets, usage | Style of the answers, longest answer, memory for the conversation |
| Port, direct access, what happens when it is not used | Permission to run the code of the model |

If the new model does not start, or does not answer, the former one comes back with all its settings, and the page says why. For voice, transcription and image models, Nadir checks that the model is loaded, not what it makes: try it yourself.

**Go back to…** brings the former model back later, with its own settings, as long as its files are there. Nadir never deletes them. The page also lists the dates of the past changes.

After a change of embedding model, your apps must index their documents again.

An assistant connected with MCP cannot replace a model.

## Memory: speed or room

Some models have very large tables, and each word reads only a few lines of them: Qwen3.8 Flash Next, for example. These tables can stay on the disk. The answers are the same, and the model needs less memory.

In the same way, a model with experts asks only a few of them for each word. When it is larger than the free memory, a part of its experts can stay on the disk. It is then several times slower.

For these models only, the details of the model in **Models** show **Memory**. A model with experts shows it when it takes more than half of the memory that models can use.

| Choice | What it does |
|---|---|
| **Automatic** | Performance when there is room at the start. If not, Economy |
| **Performance** | Everything is in memory: the fastest. The model does not start when there is no room |
| **Economy** | The tables stay on the disk, even when there is room. Experts go there only if the model does not fit, before any other model is stopped for them |

A change restarts the model. In **Automatic**, Nadir decides only when a model starts, in this order:

1. There is room: everything goes in memory.
2. If not, the models that sleep when nobody uses them stop. A model that stays ready, or that you chose never to stop, is left alone.
3. If it is not enough, the model starts in Economy, with its tables on the disk. Its details say how much memory was missing.
4. If it is still not enough, as many experts as needed stay on the disk too, up to half of them. The page says it before the start.
5. If it still does not fit, it does not start, and the page names the models to turn off.

Nadir never restarts a model that runs to change its mode.

Measured with Qwen3.8 Flash Next in 4 bits, on a Mac Studio M5 Ultra, with the model on an external disk:

| | Performance | Economy |
|---|---|---|
| Memory | 106 GB | 77 GB |
| Writing | 120 tokens per second | 104 |
| First word after a text of 7,800 tokens | 2.0 s | 4.0 s |

With experts on the disk, `Qwen3.5-397B-A17B-4bit` (209 GB) on the same Mac:

| Experts in memory | Memory | First answer | Next answers |
|---|---|---|---|
| Three quarters | 160 GB | 3 to 4 tokens per second | 8 to 11 |
| Half | 109 GB | 3 to 5 | 6 to 7 |

A long text takes time to read: 5,400 tokens in a little more than a minute. No copy of the model is needed. Fast generation (MTP) is off, because it would be slower. To make it faster, turn off other models, then restart it. The reasons are in [ADR 012](https://github.com/assiadialeb/nadir-mlx/blob/main/adr/012-experts-on-the-disk.md).

The disk must stay connected while the model runs. A slow disk makes Economy slower: with experts on the disk, use an SSD that reads at least 2 GB per second.
