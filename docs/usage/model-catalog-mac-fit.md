# Mac-aware model catalog

The **Discover** page compares each checkpoint against your local Mac profile (unified RAM and a coarse bandwidth class derived from the CPU brand string).

## Search scope

- **Search text** covers all publishers and formats on Hugging Face. MLX repos come first; the others are marked *Not made for MLX* and may not run in Nadir. The words can be in any order: `qwen flash` finds *Qwen3.8-Flash*.
- **No search text** lists the most downloaded MLX repos, from all publishers.
- **mlx-community only** limits both to the `mlx-community` publisher.

Local folders are named after the repo without its publisher, so Nadir refuses to download a model whose folder already holds another publisher's model. Delete the first one, then download the other.

## Will it run? The three levels of support { #support-levels }

**Discover** and **Models** say how well Nadir supports each model.

| Level | Meaning |
|-------|---------|
| **Tuned for Nadir** | Nadir has settings made for this family, and the family was tried in Nadir |
| **Works with safe settings** | An engine of Nadir knows this architecture. Nadir starts the model with general settings. This model was not tried one by one |
| **Not supported** | No engine of Nadir knows this architecture. Discover gives its name, and does not download the model. A new version of Nadir may know it |

**Support not known** is not a level: Hugging Face does not tell the architecture, or the model is not made for MLX. You can download it, but it may not run.

The families tuned today: Gemma 4, Qwen4, Mistral 5, Flux.1 lite, Whisper, Parakeet and Kokoro.

A level is not a promise for each task. After its first start, Nadir checks what a chat model really does: see [What a model can do](model-checks.md).

!!! note "Requests to Hugging Face"
    The architecture comes with the search, in the same request. For a model that was not in a search, Nadir asks once, and keeps the answer until it restarts.

### Text models and the two engines

Nadir has two engines for chat: mlx-lm, and mlx-vlm for the models that read images. Some new text models are only known by mlx-vlm. Nadir then uses it by itself: there is nothing to choose. When both know a text model, Nadir uses mlx-lm.

Such a model is shown as **Text**. It does not read images: a request with an image gets an error that says it, on the four chat APIs. In `/v1/models`, its `launch_mode` is `MULTIMODAL`, the name of the engine, and `metadata.nadir.reads_images` is `false`.

### oQ models

Some names end with `oQ4`, `oQ3.5e` or `oQ6e-mtp`. These models are compressed layer by layer: the layers that matter most keep more bits. The number is the average.

| In the name | What it is | In Nadir |
|-------------|------------|----------|
| `oQ4` | A number of bits for each layer | Yes |
| `oQ4e` | The same, rounded with more care | Yes |
| `oQ4h` | Files that only the app that made them can read | **No**: Nadir says it before the download, and refuses to start it |
| `…-mtp` | The model includes its accelerator | Yes: choose the profile **Fast generation (MTP)** in **Options…** |

Nadir shows the level (`oQ4e`) in Discover and in Models, and uses the average number of bits to tell whether the model fits this Mac.

## Footprint estimate (MLX-127)

Catalog badges use the same **planned TEXT footprint** as LRU eviction planning:

- **Weights** — **total** parameter count × quantization bits × runtime factor (1.15)
- **KV cache** — generic transformer shape by parameter tier × `NADIR_MEMORY_PLANNING_CONTEXT_TOKENS` × parallel sequences cap
- **Prompt cache** — RAM-aware entry count × prefix KV budget

Parameter count prefers Hugging Face `safetensors.total` when the API returns it (`expand=safetensors`); otherwise the name regex (`235B`, `30B`, …) is used.

!!! important "MoE keeps all experts in memory"
    Names like `30B-A3B` or `235B-A22B` advertise **active** experts for generation bandwidth.
    Resident weights still include **every** expert. Nadir sizes memory from the **total**
    parameter count. The active count only boosts the interactive **speed** score
    (sort *Best for this Mac*), never the fit tier.

!!! warning "Advisory only"
    Badges **never block** download. Peak runtime memory can exceed the estimate when you raise context, concurrency, multimodal inputs, or prompt-cache limits.

## Fit tiers

| Tier | UI copy | Meaning |
|------|---------|---------|
| Comfortable | Fits this Mac | Planned footprint ≤ ~55% of (RAM − reserve) |
| Tight | Tight fit | Planned footprint ≤ `min(~85% of budget, limit of macOS for the GPU)` |
| Too large | Too large for this Mac | Above tight threshold |
| Unknown | (no badge) | Missing parameter hint or RAM detection failed |

Reserve defaults to `NADIR_MEMORY_RESERVE_GB` (4 GiB). The limit of macOS is read on the Mac: its share of the memory is not the same on every Mac, and a [setting](instance-lifecycle.md#environment-variables) can change it. Nadir uses 75% of the memory only when it cannot read the limit.

Planning knobs are documented in the [server config reference](server-config-reference.md) (`NADIR_MEMORY_PLANNING_*`).

RAM and chip class are read once per catalog page from the host (`sysctl hw.memsize` / CPU brand) and cached briefly in-process — not hard-coded to any Mac SKU.

## Recommendation scoring (MLX-130)

Sort **Best for this Mac** (the default) boosts models that:

- Fit comfortably or tightly on this machine
- Are **MoE** (lower active weights → better bandwidth utilization for tok/s)
- Use **4-bit / DWQ-class** quantizations for interactive chat
- Match instruct/chat naming

**TTFT** (time to first token) is driven by cold load, prefill, and thinking — use warm instances, prompt cache, and smaller **active** weights (MoE). **Tok/s** is mostly memory-bandwidth bound; speculative decode / MTP improves generation speed, not first-token latency.

Optional filter **Fits this Mac** hides models marked *Too large for this Mac*.

## Related

- Instance LRU and footprint: [instance lifecycle](instance-lifecycle.md)
- Gateway concurrency (parallel sequences affect planning): [Nadir Gateway](nadir-gateway.md)
