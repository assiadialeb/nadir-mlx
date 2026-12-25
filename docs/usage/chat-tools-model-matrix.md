# Chat tools & structured output — model matrix

Qualification status for OpenAI-style chat extensions via Nadir Gateway → mlx-lm / mlx-vlm.

!!! warning "Living document"
    Update this table when you validate a new MLX weight on Apple Silicon. Gateway behaviour is identical for all rows — differences are **upstream only**.

Last updated: June 2026.

## Legend

| Symbol | Meaning |
|--------|---------|
| ✅ | Validated or natively supported by mlx-lm with correct `tokenizer_config.json` |
| ⚠️ | Relay works; the model may ignore the tools |
| ❌ | Not supported / wrong launch mode |

## Gateway (all TEXT / MULTIMODAL aliases)

| Feature | Gateway |
|---------|---------|
| `tools` + `tool_choice` | ✅ no truncation |
| `response_format` | ✅ imposed by the engine |
| Upstream error passthrough | ✅ HTTP status + JSON body |
| SSE `stream: true` with tools | ✅ relay |

## TEXT models (mlx-lm)

| Model family | Tools | `json_object` | `json_schema` | Notes |
|--------------|-------|---------------|---------------|-------|
| **Qwen3-Coder** (`mlx-community/Qwen3-Coder-*`) | ✅ | ✅ | ✅ | Requires `tool_parser_type: qwen3_coder` in `tokenizer_config.json` |
| **Qwen3** instruct (tool_parser in config) | ✅ | ✅ | ✅ | Depends on mlx-community `tokenizer_config.json` |
| **MiniMax M2** variants | ✅ | ✅ | ✅ | `tool_parser_type: minimax_m2` |
| **Qwen2.5** instruct | ⚠️ | ✅ | ✅ | Chat works; tools often ignored without parser metadata |
| **Gemma 3 / 4** text & VLM | ⚠️ | ✅ | ✅ | Use for chat/VLM; tool calling not primary focus |
| **Llama 3.x** instruct | ⚠️ | ✅ | ✅ | No native tool parser in most MLX builds |

## MULTIMODAL (mlx-vlm)

| Feature | Status | Notes |
|---------|--------|-------|
| `tools` on `/v1/chat/completions` | ⚠️ | Follow mlx-vlm server capabilities; gateway relays |
| Vision + tools | ⚠️ | Validate per model in UI before production agent use |
| **Qwen4** (text and vision) | ✅ | `Qwen3.8-Flash-Next-4bit` used the tools of Nadir in the Playground. See the [Qwen4 runbook](gateway-runbooks/qwen4.md) |

## Structured output

`json_object` and `json_schema` are **imposed** on the answer in Text and Multimodal mode: the model cannot write anything else. The names and the types of the fields follow the schema, but the values are still the work of the model: check them.

- With `json_object` alone, the model chooses the fields. Ask for them in the message, or send a schema.
- `max_tokens` can still cut the answer: `finish_reason` is then `length`, and the JSON is not complete.
- With fast generation (MTP), an answer in a JSON format is written at the usual speed. The other answers of the model stay fast, even at the same time.
- A Text model with a draft model cannot follow a format: Nadir answers 400 and says what to change.

See also [JSON format and choice of a tool](nadir-gateway-coverage-matrix.md#json-format-and-choice-of-a-tool).

## How to check tool support on a running instance

```bash
# Direct instance (replace port)
curl -s http://127.0.0.1:11400/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d @- <<'EOF'
{
  "model": "default_model",
  "messages": [{"role": "user", "content": "Call ping"}],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "ping",
        "parameters": {"type": "object", "properties": {}}
      }
    }
  ]
}
EOF
```

Inspect `choices[0].message.tool_calls` and instance logs for mlx-lm warnings.

## References

- [gateway-runbooks/chat.md](gateway-runbooks/chat.md)
- mlx-lm: [PR #217](https://github.com/ml-explore/mlx-lm/pull/217)
