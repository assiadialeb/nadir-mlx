# Runbook — Gateway IMAGE

Validate `POST /v1/images/generations` through Nadir Gateway (`:11380`) for a **RUNNING** mflux instance (FLUX, Z-Image, etc.).

## Prerequisites

- Nadir is open. The examples are commands for the **Terminal** app; if Nadir asks for a key, add `-H "Authorization: Bearer $NADIR_KEY"`
- With an [installation from source](../../from-source.md) only: the optional image packages
- IMAGE instance **Running** with gateway alias (e.g. `Flux-1`)
- Confirm exact alias via `GET /v1/models` — aliases are **case-sensitive**

## Timeouts

An image takes longer than a chat. Nadir waits 5 minutes at most. For a slow `quality` or a large size, allow more in the [`.env` file](../../configuration.md#the-env-file), then restart Nadir:

```bash
NADIR_GATEWAY_PROXY_TIMEOUT_SECONDS=600
```

Upstream supports `response_format: b64_json` (default) and **`url`** (local PNG served by the gateway).

For `url`, files are stored under `data/generated_images/` and exposed at:

`GET http://127.0.0.1:11380/v1/images/files/{id}`

That path is **intentionally public** (unguessable UUID) so `<img src="…">` works without sending an API key. Prefer loopback or a private network; rotate / TTL via `IMAGE_OUTPUT_TTL_SECONDS`.

Configure the public base if clients reach the gateway via another host:

```bash
NADIR_GATEWAY_PUBLIC_BASE_URL=http://127.0.0.1:11380
IMAGE_OUTPUT_TTL_SECONDS=3600
```

`POST /v1/images/edits` and `/v1/images/variations` return **501** in v1 (mflux txt2img only).

## 1. Discovery

```bash
curl -s http://127.0.0.1:11380/v1/models | python3 -m json.tool
```

**Expected:** alias with `"metadata": {"launch_mode": "IMAGE"}`.

Optional — read upstream defaults (direct instance port, for tuning):

```bash
curl -s http://127.0.0.1:11400/v1/image/defaults | python3 -m json.tool
```

## 3. URL response format

```bash
curl -s http://127.0.0.1:11380/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Flux-1",
    "prompt": "A red apple on a wooden table",
    "quality": "fast",
    "response_format": "url",
    "n": 1
  }' | python3 -m json.tool
```

Fetch the PNG (same host, no external CDN):

```bash
curl -s -o /tmp/nadir-gateway-flux-url.png "http://127.0.0.1:11380/v1/images/files/<file_id>"
file /tmp/nadir-gateway-flux-url.png
```

## 4. Fast generation (smoke test, b64_json)

Use `quality: fast` for a quicker first run:

```bash
tmp=$(mktemp)
code=$(curl -s -o "$tmp" -w "%{http_code}" http://127.0.0.1:11380/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Flux-1",
    "prompt": "A red apple on a wooden table, studio lighting",
    "quality": "fast",
    "response_format": "b64_json",
    "n": 1
  }')
python3 - "$tmp" "$code" <<'PY'
import base64, json, sys
path, http_code = sys.argv[1], sys.argv[2]
payload = json.loads(open(path, encoding="utf-8").read())
if http_code != "200" or "data" not in payload:
    print(json.dumps(payload, indent=2), file=sys.stderr)
    sys.exit(1)
b64 = payload["data"][0]["b64_json"]
open("/tmp/nadir-gateway-flux-test.png", "wb").write(base64.b64decode(b64))
print("OK — saved /tmp/nadir-gateway-flux-test.png", len(b64), "b64 chars")
PY
rm -f "$tmp"
```

**Expected:** HTTP 200 within timeout, non-empty `b64_json`, PNG decodable.

## LoRAs

A LoRA is a small file that adds a style or a subject to an image model.

1. Put the file in the models folder, for example `loras/pixel-art.safetensors`.
2. In the options of the model, write this in **Advanced (JSON)**, then save and start the model again:

    ```json
    {"loras": [{"path": "loras/pixel-art.safetensors", "scale": 1}]}
    ```

- `path` starts from the models folder. `scale` is the strength, from -4 to 4, and 1 when you do not write it. You can write several files.
- **Look at an image before you use it.** When the strength is too high, the image is only noise, and nothing says so. Try 0.5, then 0.1. When nothing changes, try 2. In our tests with FLUX.2 klein 4B, a pixel art LoRA destroyed the image at 0.2 and was right at 0.06, and a yarn LoRA was hardly seen at 1 and clear at 2.
- The file must be made for your model: one of FLUX.2 klein 4B does not work with FLUX.1. Otherwise the model does not start, and **Models** gives the reason.
- Flux, FLUX.2 klein, Z-Image and Qwen-Image take LoRAs. FIBO does not.
- The LoRAs are there for every image of the model. A [specialized model](../specialized-models.md) cannot have its own.
- Many LoRAs do nothing without a word in the prompt, such as `Y4RN_ART`: read the page of the LoRA, and its licence.

## 5. Wrong route (negative test)

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Flux-1",
    "messages": [{"role": "user", "content": "Hi"}]
  }'
```

**Expected:** HTTP **400** (`unsupported_endpoint`).

!!! tip "Latency"
    First generation after model load may take 1–3 minutes even in `fast` mode. Increase `NADIR_GATEWAY_PROXY_TIMEOUT_SECONDS` if you see `504 gateway_timeout`.

## Troubleshooting

| HTTP | Cause | Action |
|------|--------|--------|
| 404 | Wrong alias casing | Use exact id from `GET /v1/models` |
| 504 | Gateway timeout | Raise `NADIR_GATEWAY_PROXY_TIMEOUT_SECONDS`, use `quality: fast` |
| 400 | `url` misconfigured | Set `NADIR_GATEWAY_PUBLIC_BASE_URL` if clients use another host |
| 404 | Image file expired | Regenerate; default TTL 3600s (`IMAGE_OUTPUT_TTL_SECONDS`) |
| 501 | edits / variations | Not supported v1 — use generations |
| 400 | Empty prompt | Provide non-empty `prompt` |
| 503 | Instance not RUNNING | Start it on the **Models** page |
