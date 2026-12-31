# Runbook — Mistral 5

For **Mistral 5 Nano**, named **NemoChonk** by Mistral during its preview. It always runs as **Vision** in Nadir, also for text only: the Text engine (mlx-lm) does not know it, so Nadir does not offer it.

## 1. Choose a version

| Version | Runs in Nadir | Fast generation |
|---------|---------------|-----------------|
| `mistralai/NemoChonk-Nano-95B-A7B-Preview`, as Mistral publishes it | Yes | Yes |
| `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`, compressed: the fastest | Yes | Yes |
| Another conversion whose `config.json` says `mistral_large5`, with text and images | Should run, not tried | Only when its name ends with `-mtp` |
| A conversion whose `config.json` says `mistral5` | Not tried | No: it leaves the accelerator out |
| Another name in `config.json`, such as `nemochonk` | **No** | No |
| An `oQ…h` version | **No**: only the app that made it can read it | No |

`mistral_large5` is only the technical name of these conversions: it is Mistral 5 Nano or Flash, not a larger model. **Mistral 5 Flash** has the same architecture, and was not tried: it takes 243 GB compressed and 258 GB in the original version.

The support comes from the engine that Nadir installs, `mlx-vlm==0.8.6`: there is nothing to add.

**Memory:** count the size of the download (63 GB, or 59 GB for oQ4e), plus the conversations. The fast generation adds its own part.

**Licence:** Mistral has its own licence for this model. A company whose group makes more than 1 billion US dollars a year, or that sells access to models, needs an agreement with Mistral, except for a temporary internal test. Read `LICENSE.md` in the model.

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

It helps for one request at a time, and slows the model down when several arrive together. Measured on an M5 Ultra with 256 GB, answers of 400 tokens, in tokens per second:

| | Original, without | Original, with | oQ4e, without | oQ4e, with |
|---|---------|------|---------|------|
| One request, text | 49 | 57 | 73 | **82** |
| One request, code | 47 | 54 | 73 | **91** |
| One request, JSON | 47 | 59 | 73 | **90** |
| Four requests together, in all | 115 | 55 | **215** | 118 |

The two versions were not measured on the same day, nor with the same version of Nadir.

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
| "does not include the accelerator" when you save | A conversion without MTP | Choose the original version or an `-mtp` one, or remove `draft_model` |
| "The installed mlx-vlm does not support model type …" | This conversion is written in another way | Choose a version of the table above |
| An empty answer | The limit of the app stopped the model while it was thinking | Raise `max_tokens` in the app, or choose **Low** |

## See also

- [Draft / MTP compatibility matrix](../draft-mtp-compatibility-matrix.md)
- [Vision model matrix](../vlm-vision-model-matrix.md)
