# Runbook — Gateway VLM (vision E2E)

Validate multimodal `POST /v1/chat/completions` with **images in messages** through Nadir Gateway (`:11380`).

!!! note "Gateway vs mlx-vlm"
    The gateway **relays** the full JSON body (including base64 image data). Vision encoding and inference run on the **MULTIMODAL** instance (mlx-vlm).

## Prerequisites

- Nadir is open. The examples are commands for the **Terminal** app; if Nadir asks for a key, add `-H "Authorization: Bearer $NADIR_KEY"`
- **MULTIMODAL** instance **Running** (e.g. Gemma 3/4 VLM, Qwen-VL) with a known alias
- Alias listed in `GET /v1/models` with `"metadata": {"launch_mode": "MULTIMODAL"}`

## 1. Discovery

```bash
curl -s http://127.0.0.1:11380/v1/models | python3 -m json.tool
```

## 2. Text-only sanity check (same route)

```bash
curl -s http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<vlm-alias>",
    "messages": [{"role": "user", "content": "Say hello in one word."}],
    "max_tokens": 16
  }' | python3 -m json.tool
```

## 3. Vision — base64 inline (recommended, air-gapped)

Build a data URI from a local PNG/JPEG:

```bash
IMAGE_B64=$(python3 - <<'PY'
import base64
from pathlib import Path
path = Path("<path-to-image.png>")
print(base64.b64encode(path.read_bytes()).decode("ascii"))
PY
)

curl -s http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "$(python3 - <<PY
import json
payload = {
    "model": "<vlm-alias>",
    "max_tokens": 128,
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image in one sentence."},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,${IMAGE_B64}"}
            }
        ]
    }]
}
print(json.dumps(payload))
PY
)" | python3 -m json.tool
```

**Expected:** HTTP 200, `choices[0].message.content` describes the image plausibly.

## 4. Vision — what an image can be

- In the request: `data:image/png;base64,…`. It always works.
- A public web address, `http` or `https`. The gateway downloads it: 20 MB, 15 seconds and 20 images at most.
- The link of an image that Nadir made, see below.

The path of a file is refused, and so is the address of this Mac or of your network. Videos are refused too.

!!! warning "One page per request with an OCR model"
    An OCR model, such as GLM-OCR, is made to read one page. With several pictures in one request, it skips pages, mixes others and ends early: in our test with 12 pages, less than half of the text came back. Send one request for each page, then put the answers together. Always write a short instruction, such as `Free OCR.`: without one, DeepSeek-OCR-2 invented texts and repeated itself. The [Playground](../playground.md) does it for you.

## 5. Vision — gateway-hosted PNG

If you generated an image with `response_format: url`, reuse the local gateway URL:

```bash
# After POST /v1/images/generations with response_format url → capture file URL
curl -s http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<vlm-alias>",
    "max_tokens": 128,
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe the generated image."},
        {"type": "image_url", "image_url": {"url": "http://127.0.0.1:11380/v1/images/files/<file_id>"}}
      ]
    }]
  }' | python3 -m json.tool
```

!!! warning "Air-gapped policy"
    External `https://` image URLs require outbound network on the Mac. Prefer base64 in isolated environments.

## 6. Streaming vision

```bash
curl -N http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<vlm-alias>",
    "stream": true,
    "max_tokens": 128,
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe briefly."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<base64>"}}
      ]
    }]
  }'
```

**Expected:** `text/event-stream` chunks. First-token latency is higher than text-only chat.

## 7. Negative tests

```bash
# Legacy completions on VLM alias → 400
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:11380/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "<vlm-alias>", "prompt": "Hi"}'
```

**Expected:** HTTP **400** (`unsupported_endpoint`).

## Troubleshooting

| Symptom | Cause | Action |
|---------|--------|--------|
| 404 | Unknown alias | Check `GET /v1/models` |
| 503 | The model is stopped | Start it on the **Models** page |
| 502 / 504 | Upstream timeout | Increase `NADIR_GATEWAY_PROXY_TIMEOUT_SECONDS`; shrink image |
| 200 but ignores image | Text-only payload | Use `content` array with `image_url` block |
| Wrong image in multi-image message | mlx-vlm limitation | Send one image per request ([matrix](../vlm-vision-model-matrix.md)) |
| Garbage output | MLX / model mismatch | Update Nadir; read the log of the model |
| `(1, 1, 1), \|u1` on tiny PNG | Image too small for mlx-vlm / PIL | Use ≥32×32 RGB; real photo or script in [matrix](../vlm-vision-model-matrix.md) |

## References

- [chat-tools-model-matrix.md](../chat-tools-model-matrix.md)
- [gateway-runbooks/chat.md](chat.md) (tools / JSON on VLM)
