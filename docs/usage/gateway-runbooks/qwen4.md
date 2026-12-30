# Runbook — Qwen4

For **Qwen4-35B-A3B** and **Qwen3.8-Flash-Next**, which share the same engine.

They run as **Vision** in Nadir, also for text only: the Text engine (mlx-lm) does not know them, so Nadir does not offer it. A version without its image part is shown as **Text**, and Nadir runs it with the same engine: see [Text models and the two engines](../model-catalog-mac-fit.md#text-models-and-the-two-engines).

## 1. Choose a version

| Version | Fast generation | Runs without the code of the model |
|---------|-----------------|-------------------------------------|
| `Qwen4-35B-A3B-4bit`, `-6bit`, `-8bit` | No | Yes |
| `Qwen4-35B-A3B-oQ…-mtp`, `-affine8-mtp` | Yes | **No** |
| `Qwen3.8-Flash-Next-4bit` | No | Yes |
| `Qwen3.8-Flash-Next-4bit-mtp`, `-oQ4-mtp` | Yes | Yes |

!!! warning "The code of the model"
    Some versions of Qwen4-35B-A3B have no conversation template: they write the conversation with Python code of their own. They answer only when **Allow the code of the model** is on. This runs a program downloaded from Hugging Face on your Mac: do it only if you trust its author. Nadir never turns it on by itself, and tells you in **Options…** when a model needs it.

**Memory:** count the size of the download, plus the conversations. These models contain a large table (12.8 GB for a 4-bit Qwen4-35B-A3B). Some apps, such as oMLX, can leave it on the disk. Nadir keeps it in memory.

## 2. Start it

1. In **Models**, click **Options…**
2. For a `-mtp` version, choose the **Performance** profile **Fast generation (MTP)**
3. Click **Start**

The profile writes this in **All settings (JSON)**. `draft_model` is the folder of the model itself:

```json
{
  "draft_kind": "mtp",
  "draft_model": "Qwen3.8-Flash-Next-4bit-mtp"
}
```

**Longest answer:** 8192 tokens when the app does not say. These models can think before they answer, and 512 would often stop them before the answer.

## 3. Check it

```bash
curl -s http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <your key>" \
  -d '{
    "model": "<name in your apps>",
    "messages": [{"role": "user", "content": "Reply with the word ok."}]
  }' | python3 -m json.tool
```

With the fast generation, the log of the model says `Drafter ready; speculative decoding enabled.`

### What it brings

`Qwen3.8-Flash-Next-4bit-mtp` on an M5 Ultra with 256 GB, answers of 300 tokens, without thinking. Average of three measures, in tokens per second for all the requests together:

| Requests together | Text, without / with | Code, without / with | JSON, without / with |
|---|---|---|---|
| 1 | 36 / **44** | 30 / **45** | 31 / **51** |
| 2 | 47 / **60** | 45 / **73** | 45 / **81** |
| 4 | 86 / **94** | 84 / **99** | 83 / **102** |
| 8 | **145** / 111 | **140** / 129 | **151** / 135 |

The accelerator rests by itself when the model writes faster alone: often with several requests together, sometimes with one, when its text is hard to guess. It then looks from time to time whether it can help again. You have nothing to choose: keep it on. The change is immediate, and concerns the answers in progress too.

| Requests together | Without | With, before | With, now |
|---|---|---|---|
| 1 | 42 | 60 | **62** |
| 4 | 98 | 114 | **114** |
| 8 | **166** | 142 | 154 |

Second measure, answers of 200 tokens, in tokens per second for all the requests together. `Qwen4-35B-A3B` was not measured, and works in the same way.

To check on your Mac, run the same benchmark with and without the profile.

## Optional: split the accelerator

Not needed with Nadir. It is useful to share one accelerator between several folders:

```bash
python -m mlx_vlm.split_mtp --help
```

Put the result in the models folder, and give its folder name in `draft_model`.

## Problems

| What you see | Cause | What to do |
|--------------|-------|------------|
| "does not include the accelerator" when you save | The version has no MTP | Choose a `-mtp` version, or remove `draft_model` |
| The log says `contains custom code` or `chat_template is not set` | The model needs its own code | See the warning above, or choose a version that does not need it |
| The answer stops early | The app asks for a short answer | Raise `max_tokens` in the app |
| Strange text, without meaning | An old conversion of Qwen3.8 | Download a version from `mlx-community` again |

## See also

- [Draft / MTP compatibility matrix](../draft-mtp-compatibility-matrix.md)
- [Vision model matrix](../vlm-vision-model-matrix.md)
