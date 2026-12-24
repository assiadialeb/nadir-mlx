# Runbook — Mistral 5

For **Mistral 5 Nano (NemoChonk)**. It always runs as **Vision** in Nadir, also for text only: the Text engine (mlx-lm) does not know it, so Nadir does not offer it.

## 1. Choose a version

| Version | Runs in Nadir | Fast generation |
|---------|---------------|-----------------|
| `mistralai/NemoChonk-Nano-95B-A7B-Preview`, as Mistral publishes it | Yes | Yes |
| A conversion (its `config.json` says `mistral5`) | Not tried | No: a conversion leaves the accelerator out |
| Mistral Large 5 (`mistral_large5`) | **No** | No |

The support comes from the engine that Nadir installs, `mlx-vlm==0.8.6`: there is nothing to add. This version does not know Mistral Large 5. Nadir then says that the installed mlx-vlm does not support the model, and does not start it.

**Memory:** count the size of the download (63 GB), plus the conversations. The fast generation adds its own part.

## 2. Start it

1. In **Models**, click **Options…**
2. If you use it for one request at a time, choose the **Performance** profile **Fast generation (MTP), one request at a time**: see [Fast generation](#3-fast-generation)
3. Choose the **Reasoning** level: see below
4. Click **Start**

The profile writes this in **All settings (JSON)**. `draft_model` is the folder of the model itself, there is nothing to split or to download:

```json
{
  "draft_kind": "mtp",
  "draft_block_size": 2,
  "draft_model": "NemoChonk-Nano-95B-A7B-Preview"
}
```

**Longest answer:** 8192 tokens when the app does not say, because the reasoning counts too.

## 3. Fast generation

It helps for one request at a time, and slows the model down when several arrive together. Measured on an M5 Ultra with 256 GB, answers of 400 tokens:

| | Without | With |
|---|---------|------|
| One request, text | 49 tokens/s | 57 tokens/s |
| One request, code | 47 tokens/s | 54 tokens/s |
| One request, JSON | 47 tokens/s | 59 tokens/s |
| Four requests together, in all | **115 tokens/s** | 55 tokens/s |

Leave it out when several apps or agents use the model. Nadir tells you when your real use does not fit: see [Is it useful for you?](../draft-mtp-compatibility-matrix.md#is-it-useful-for-you) A larger `draft_block_size` than 2 was never faster here.

## 4. Reasoning

This model always thinks before it answers. **Low** is the fastest, **High** is its standard level, and **Max** is for the difficult questions. An app can ask for another level: see [Models that always think](../nadir-gateway.md#models-that-always-think).

## 5. Check it

```bash
curl -s http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <your key>" \
  -d '{
    "model": "<name in your apps>",
    "reasoning_effort": "low",
    "messages": [{"role": "user", "content": "Reply with the word ok."}]
  }' | python3 -m json.tool
```

With the fast generation, the log of the model says `Drafter ready; speculative decoding enabled.`

To see what it brings, run the same benchmark with and without the profile.

## Problems

| What you see | Cause | What to do |
|--------------|-------|------------|
| "does not include the accelerator" when you save | A conversion without MTP | Choose the original version, or remove `draft_model` |
| "The installed mlx-vlm does not support model type 'mistral_large5'" | The engine does not know this model yet | Wait for a version of Nadir with a newer engine |
| An empty answer | The limit of the app stopped the model while it was thinking | Raise `max_tokens` in the app, or choose **Low** |

## See also

- [Draft / MTP compatibility matrix](../draft-mtp-compatibility-matrix.md)
- [Vision model matrix](../vlm-vision-model-matrix.md)
