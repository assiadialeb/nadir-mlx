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
2. Choose the **Performance** profile **Fast generation (MTP)**
3. Choose the **Reasoning** level: see below
4. Click **Start**

The profile writes this in **All settings (JSON)**. `draft_model` is the folder of the model itself, there is nothing to split or to download:

```json
{
  "draft_kind": "mtp",
  "draft_model": "NemoChonk-Nano-95B-A7B-Preview"
}
```

**Longest answer:** 8192 tokens when the app does not say, because the reasoning counts too.

## 3. Reasoning

This model always thinks before it answers. **Low** is the fastest, **High** is its standard level, and **Max** is for the difficult questions. An app can ask for another level: see [Models that always think](../nadir-gateway.md#models-that-always-think).

## 4. Check it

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
