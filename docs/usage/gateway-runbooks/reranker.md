# Runbook — Gateway RERANKER

Validate `POST /v1/rerank` through Nadir Gateway (`:11380`) for a **RUNNING** reranker instance.

## Prerequisites

- Nadir is open. The examples are commands for the **Terminal** app; if Nadir asks for a key, add `-H "Authorization: Bearer $NADIR_KEY"`
- A ranking model **Running** (see below)
- Gateway alias configured (e.g. `ranking`)

!!! note "Required model field"
    The gateway routes via the JSON `model` field (your alias). Even when the upstream reranker ignores it, **`model` is required** on the gateway.

## Choose a model

| Model | Licence | Commercial use | Score |
|---|---|---|---|
| **Qwen3-Reranker** 0.6B, 4B or 8B, for example `mlx-community/Qwen3-Reranker-4B-mxfp8` | Apache 2.0 | Yes | 0 to 1: the probability that the document answers |
| **Jina v3**, for example `mlx-community/jina-reranker-v3-4bit-mxfp4` | CC BY-NC 4.0 | Only with an agreement with Jina AI | -1 to 1 |

Start with Qwen3-Reranker. The 4B version uses about 5 GB of memory. The licence is the one shown on Hugging Face in December 2026: check it before you sell a service.

Nadir does not run the other ranking models: `bge-reranker`, or `Qwen3-VL-Reranker`, which reads images. Discover and Models say so.

Qwen3-Reranker reads up to 8,192 tokens for each document, about 25,000 characters: Nadir leaves out the end of a longer one. Cut long documents into passages for better results.

!!! note "Compare the scores of one model only"
    The two families do not use the same scale. If your app keeps the documents above a limit, choose this limit again when you change the model.

## 1. Discovery

```bash
curl -s http://127.0.0.1:11380/v1/models | python3 -m json.tool
```

Confirm alias with `"launch_mode": "RERANKER"`.

## 2. Rerank request

```bash
curl -s http://127.0.0.1:11380/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<alias>",
    "query": "What is Python?",
    "documents": [
      "Python is a programming language.",
      "The weather is sunny today.",
      "Python supports machine learning libraries."
    ],
    "top_n": 2,
    "return_documents": true
  }' | python3 -m json.tool
```

**Expected:** HTTP 200, `results` sorted by `relevance_score` descending; Python-related docs rank higher.

## 3. Empty documents

```bash
curl -s http://127.0.0.1:11380/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<alias>",
    "query": "test",
    "documents": []
  }' | python3 -m json.tool
```

**Expected:** HTTP 200, `"results": []`.

## 4. Wrong route (negative test)

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<alias>",
    "messages": [{"role": "user", "content": "Hi"}]
  }'
```

**Expected:** HTTP **400**.

## Troubleshooting

| HTTP | Cause | Action |
|------|--------|--------|
| 400 | Missing `model` | Always pass gateway alias in `model` |
| 404 | Unknown alias | Check the name on the **Models** page |
| 503 | Instance stopped | Start it on the **Models** page |
| 500 upstream | The ranking failed | Read the log of the model in **Models** |
