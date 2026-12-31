# Draft / MTP compatibility matrix

Reference for speculative decoding options in Nadir MLX by **modality** and **model family**.

## Modality overview

| Modality | Launch mode | Mechanism | `advanced` keys |
|----------|-------------|-----------|-----------------|
| Text LLM | `TEXT` | mlx-lm speculative decoding | `draft_model`, `num_draft_tokens` |
| Vision-language | `MULTIMODAL` | mlx-vlm drafters | `draft_model`, `draft_kind`, `draft_block_size`, … |

!!! note "TEXT MTP"
    mlx-lm does not expose `--draft-kind mtp` in current releases. TEXT instances use classic `draft_model` + `num_draft_tokens` only. MTP on Gemma 4 is **MULTIMODAL-only** today.

## MULTIMODAL — `draft_kind` values

| `draft_kind` | mlx-vlm support | Nadir whitelist | Notes |
|--------------|-----------------|-----------------|-------|
| *(omit)* | Auto-detect | Yes | Server infers from checkpoint |
| `dflash` | Yes | Yes | DFlash drafter |
| `eagle3` | Yes | Yes | Eagle3 drafter |
| `mtp` | Gemma 4 assistants, Qwen4, Mistral 5 | Yes | Gemma 4: a second model. Qwen4: included in the `-mtp` versions. Mistral 5: included in the original version and in the `-mtp` ones |

## Gemma 4 MTP pairing (E2B / E4B)

| Target checkpoint | Assistant `draft_model` | Generation | Nadir save |
|-------------------|-------------------------|------------|------------|
| `*-qat-4bit` / QAT | `*-assistant-bf16` | Supported | Allowed |
| `*-qat-4bit` / QAT | `*-qat-assistant-4bit` | **Crash** (reshape) | **Rejected** |
| `*-4bit` (non-QAT) | `*-assistant-bf16` | Use bf16 assistant | Allowed if assistant unquantized |
| bf16 target | bf16 assistant | Supported | Allowed |

**UI helpers:**

- Registry default: `draft_kind: mtp` for `gemma4_vlm` family
- Performance profile: **Gemma 4 E4B/E2B MTP (perf)**
- Auto-suggest: QAT target → bf16 assistant folder name

## Qwen4 (Qwen4-35B-A3B, Qwen3.8-Flash-Next)

The accelerator is inside the versions whose name ends with `-mtp`. There is nothing to split or to download: the model is its own `draft_model`, compressed or not.

| Version | `draft_model` | Nadir save |
|---------|---------------|------------|
| `*-mtp` | The folder of the model itself | Allowed |
| Without `-mtp` | None | **Rejected**: this version does not include the accelerator |
| `*-mtp`, split with `mlx_vlm.split_mtp` | The folder of the split accelerator | Allowed |

**In the app:** the profile **Fast generation (MTP)** appears only for the versions that include it. See the [Qwen4 runbook](gateway-runbooks/qwen4.md).

## Other models that include their accelerator

Some Qwen3.5 to Qwen3.8 and Gemma 4 models also include it, often with a name that ends with `-mtp`. The model is its own `draft_model`, and the profile **Fast generation (MTP)** appears in **Options…**. The other Gemma 4 models use an accelerator in another folder, as above.

## Mistral 5 (NemoChonk)

The accelerator is inside the original version and the `-mtp` ones, and the model is its own `draft_model`. The other conversions do not include it: Nadir refuses them as a `draft_model`.

**In the app:** the profile **Fast generation (MTP), one request at a time** appears only for a version that includes it. It is slower when several requests arrive together. See the [Mistral 5 runbook](gateway-runbooks/mistral5.md).

## Is it useful for you?

Fast generation helps most with one request at a time. When several arrive together, or when a text is hard to guess, Nadir measures the speed with and without it, and lets the accelerator rest when the model is faster alone: you can keep it on. This works for the families whose accelerator repeats one layer: Qwen3.5 to Qwen4, Gemma 4, GLM and Ernie 5.5. Mistral 5 does not have it: there, fast generation is slower from 2 requests together.

For a request that runs alone, the number of tokens guessed in advance follows the text: more for code, which is easy to guess, fewer for a story. It works for the models whose accelerator guesses one token after the other, such as Qwen, GLM and DeepSeek. If you set `draft_block_size`, your number stays: the Mistral 5 profile sets it to 2.

For the other cases, Nadir looks at the real use of each server over the last 7 days. When the setting does not fit this use, the details of the model in **Models** say so, with one button:

- **Turn Off**, when several requests usually run together on a model that this slows down.
- **Turn On**, when requests come one at a time and the version includes the accelerator.

Nothing changes by itself. A model that runs restarts when you click, and the button says it. **Hide** removes this advice for this server.

The advice needs at least 50 requests with an answer. Nadir keeps the last 100 requests of all the models together (`NADIR_GATEWAY_TELEMETRY_RETAIN`): a busy Nadir therefore judges on less than 7 days, and the message says since when. It appears only for the families that were measured.

## Other families (draft / speculative)

| Family | TEXT `draft_model` | MULTIMODAL `draft_kind` | Verified in Nadir |
|--------|--------------------|-------------------------|-------------------|
| Llama 3.x | Optional second checkpoint | `dflash` / `eagle3` if supported by mlx-vlm | Generic registry |
| Qwen 3 | Optional second checkpoint | Per mlx-vlm model card | Generic registry |
| Gemma 3 VLM | N/A | `dflash` / `eagle3` typical | Registry `gemma3_vlm` |
| Gemma 4 VLM | N/A | **MTP** (E2B/E4B) | Curated profiles + validation |
| Qwen4 | N/A | **MTP** (`-mtp` versions) | Curated profile + validation |
| Mistral 5 | N/A | **MTP** (original and `-mtp` versions) | Curated profile + validation |

!!! tip "When in doubt"
    Start without draft, confirm baseline chat works, then enable MTP with bf16 assistant only. See [Gemma 4 MTP runbook](gateway-runbooks/gemma4-mtp.md).

## TEXT speculative decoding

| Field | Description |
|-------|-------------|
| `draft_model` | Local folder or HF id for draft model (same process) |
| `num_draft_tokens` | Tokens per speculative step |

No `draft_kind` on TEXT until mlx-lm ships MTP server support (tracked **MLX-67**).

### MLX-67 preview flag

When testing mlx-lm nightlies that expose `--draft-kind`, set:

```bash
export NADIR_TEXT_MTP_PREVIEW=1
```

This extends the TEXT advanced whitelist with `draft_kind` and `draft_block_size`, and maps them to mlx-lm CLI flags. **Do not enable in production** until mlx-lm MTP is officially released.

| TEXT field (preview) | CLI flag | Notes |
|----------------------|----------|-------|
| `draft_kind` | `--draft-kind` | e.g. `mtp` when mlx-lm supports it |
| `draft_block_size` | `--draft-block-size` | Paired with MTP drafts |
| `draft_model` | `--draft-model` | Always available (classic speculative) |
| `num_draft_tokens` | `--num-draft-tokens` | Always available |

## Validation layers

1. **UI** — Advanced JSON whitelist per launch mode
2. **Save** — `validate_mtp_draft_advanced()` rejects known-bad Gemma 4 QAT assistants
3. **Runtime** — mlx-vlm may still fail on unsupported combos; use smoke tests and deep health

## See also

- [Server config reference](server-config-reference.md)
- [Gemma 4 MTP runbook](gateway-runbooks/gemma4-mtp.md)
