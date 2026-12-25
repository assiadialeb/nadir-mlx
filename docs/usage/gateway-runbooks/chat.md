# Runbook — Gateway CHAT (tools & JSON)

Validate `POST /v1/chat/completions` through Nadir Gateway (`:11380`) for a **RUNNING** TEXT or MULTIMODAL instance.

!!! note "Gateway vs backend"
    The gateway passes `tools` and `response_format` to the engine of the model. The engine reads the calls of tools, and Nadir imposes the JSON format there.

## Prerequisites

- Nadir is open. The examples are commands for the **Terminal** app; if Nadir asks for a key, add `-H "Authorization: Bearer $NADIR_KEY"`
- TEXT instance **Running** with a known alias (tool-capable models: see [chat-tools-model-matrix.md](../chat-tools-model-matrix.md))

## 1. Discovery

```bash
curl -s http://127.0.0.1:11380/v1/models | python3 -m json.tool
```

## 2. Basic chat

```bash
curl -s http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<alias>",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}]
  }' | python3 -m json.tool
```

**Expected:** HTTP 200, `choices[0].message.content` non-empty.

## 3. Tool calling

Use a model with `tool_parser_type` in `tokenizer_config.json` (e.g. Qwen3-Coder family).

```bash
curl -s http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<tool-capable-alias>",
    "messages": [
      {"role": "user", "content": "What is the weather in Paris?"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get weather for a city",
          "parameters": {
            "type": "object",
            "properties": {
              "city": {"type": "string"}
            },
            "required": ["city"]
          }
        }
      }
    ],
    "tool_choice": "auto"
  }' | python3 -m json.tool
```

**Expected (tool-capable model):** HTTP 200, `choices[0].message.tool_calls` with `function.name` and JSON `arguments`.

**Expected (model without tool support):** HTTP 200 with plain text, or a warning in the log of the model: it does not read the tools.

## 4. JSON object

```bash
curl -s http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<alias>",
    "messages": [
      {"role": "user", "content": "Return only JSON with keys city and country for Paris."}
    ],
    "response_format": {"type": "json_object"}
  }' | python3 -m json.tool
```

**Expected:** `message.content` is a JSON object. Nadir imposes it: the model cannot write anything else. An answer cut by `max_tokens` is not complete. See [which models can do it](../nadir-gateway-coverage-matrix.md#json-format-and-choice-of-a-tool).

## 5. JSON schema

```bash
curl -s http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<alias>",
    "messages": [
      {"role": "user", "content": "Describe Paris briefly."}
    ],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "city_fact",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "city": {"type": "string"},
            "fact": {"type": "string"}
          },
          "required": ["city", "fact"],
          "additionalProperties": false
        }
      }
    }
  }' | python3 -m json.tool
```

**Expected:** The names and the types of the fields follow the schema. The values are still the work of the model.

## 6. Streaming with tools

```bash
curl -N http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<tool-capable-alias>",
    "stream": true,
    "messages": [{"role": "user", "content": "Ping"}],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "ping",
          "parameters": {"type": "object", "properties": {}}
        }
      }
    ]
  }'
```

**Expected:** `text/event-stream` chunks; the call of a tool can come in several parts.

## Troubleshooting

| HTTP | Cause | Action |
|------|--------|--------|
| 404 | Unknown alias | Check `GET /v1/models` |
| 503 | The model is stopped | Start it on the **Models** page |
| 400 | Wrong route (e.g. EMBEDDING alias) | Use `/v1/chat/completions` only |
| 422 / 500 | Error of the engine | Read the log of the model: **Models**, then **Show log** |
| 200 but no `tool_calls` | Model lacks `tool_parser_type` | See model matrix; pick tool-capable weights |
| 200 but incomplete JSON | The answer reached `max_tokens` | Allow a longer answer |

## References

- [chat-tools-model-matrix.md](../chat-tools-model-matrix.md)
