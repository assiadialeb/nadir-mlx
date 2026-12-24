# Monitoring tool

Follow your models in the monitoring tool that you already use: how many requests, how long they take, how many tokens, which errors. Nadir sends **measures**, never the questions or the answers.

It is off until you turn it on. Nadir does not install the tool, and sends to one tool at a time.

| Tool | Tried with Nadir |
|---|---|
| [Langfuse](#langfuse) | Yes, version 4 on this Mac |
| [Phoenix](#phoenix) | Yes, version 23 on this Mac |
| [LangSmith](#langsmith) | **Not tried**: Nadir follows its documentation |
| [Opik](#opik) | **Not tried**: Nadir follows its documentation |
| [Another tool](#another-tool) | **Not tried**: it must accept OpenTelemetry messages |

## Turn it on

1. Open **Settings > Other tools > Monitoring tool**.
2. Choose your tool, then give its address and its keys.
3. Click **Test the Connection**. Nadir says what is wrong: the address, the key, or no answer. The test sends an empty message, without any measure.
4. Click **Save**, then turn on **Send the measures**. The next request is sent.

The keys go to the macOS Keychain, under "Nadir MLX". Nadir never shows them again. If you change the tool or the address, Nadir forgets the keys and asks for them again: a key never goes to another address.

!!! warning "An address that starts with http://"
    Without `https://`, anyone on the way can read the key and the measures. The page warns you when the address is not on this Mac.

## What Nadir sends

For each request that a model receives:

| Measure | Name in the message |
|---|---|
| Name of the model that the app asked for, [specialized](specialized-models.md) or not | `gen_ai.request.model` |
| Kind of request: chat, embeddings, image, speech… | `gen_ai.operation.name` |
| Tokens read, written and reused | `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens` |
| Time before the first word, for an answer sent word by word | `gen_ai.response.time_to_first_chunk` |
| Total time | start and end of the request |
| Result, and type of the error | `http.response.status_code`, `error.type` |

Nadir never sends questions, answers, instructions, what tools say or names of files.

The name is the one of the **Models** page. If you did not choose one, it is the name of the folder of the model: choose another one if it must not leave this Mac. A name that Nadir does not know is not sent, because it is a text of the app. A request without the right gateway key is not sent either.

## When the tool does not answer

Your apps see no difference: Nadir sends the measures after the answer. It keeps up to 1,000 measures and tries again. After that, it drops the oldest ones. The page shows how many were sent, wait or are lost, and why. The measures that wait are in memory: they are lost if Nadir stops.

## Langfuse

- **Address:** the one that you open in your browser, for example `http://localhost:3000` or `https://cloud.langfuse.com`.
- **Keys:** in Langfuse, open the settings of the project, then **API Keys**. Copy the public key and the secret key.

Each request is a *generation*, in **Tracing**.

## Phoenix

- **Address:** the one that you open in your browser, for example `http://localhost:6006`.
- **Key:** only if Phoenix asks people to sign in. Create it in the settings of Phoenix, under **API Keys**.
- **Project:** the project of Phoenix that receives the requests.

## LangSmith

Not tried: these values come from the documentation of LangSmith.

- **Address:** `https://api.smith.langchain.com/otel`, or `https://eu.api.smith.langchain.com/otel` in Europe. On your own server: its address, then `/api/v1/otel`.
- **Key:** an API key of LangSmith.
- **Project:** the project of LangSmith that receives the requests.

## Opik

Not tried: these values come from the documentation of Opik.

- **Address:** `https://www.comet.com/opik/api` in the cloud, or `http://localhost:5173/api` on this Mac.
- **Key** and **workspace:** only in the cloud.

## Another tool

Choose **Other (OpenTelemetry)** if your tool accepts OpenTelemetry traces over HTTP, in the binary format (`application/x-protobuf`). Give its address without `/v1/traces`, and the header that holds the key if it is not `Authorization`.

## Use a Nadir model from the tool

The other direction: the tool calls a model of Nadir, for example to grade answers. It uses the [gateway](nadir-gateway.md) as any app does, with the address and the key that you find in Nadir.

| The tool runs | Address to give |
|---|---|
| In Docker, on this Mac | `http://host.docker.internal:11380/v1` |
| On this Mac, without Docker | `http://127.0.0.1:11380/v1` |
| In the cloud | None: Nadir opens nothing to the Internet |

`11380` is the port of the app. With an installation from source, use the port that the sidebar shows.

With Docker, Nadir refuses the name `host.docker.internal` until you allow it. Add this line to the [`.env` file](../configuration.md), then restart Nadir. It does not open Nadir to your network:

```bash
NADIR_GATEWAY_ALLOWED_HOSTS=host.docker.internal
```

!!! tip "Choose the right model"
    To grade answers, Langfuse and Phoenix ask the model to call a tool. Choose a model that can do it: see the [chat tools matrix](chat-tools-model-matrix.md). The trial used Qwen3-VL-4B. A grade given by a model can be wrong: check some of them yourself.

### From Langfuse

1. In the settings of the project, open **LLM Connections** and add one with the adapter **OpenAI**.
2. Give the address above as the **Base URL**, and the key of the gateway.
3. Turn off the default models, and add the Nadir name of your model as a custom model.
4. Choose this connection and this model in your evaluator.

Langfuse on your own server refuses local addresses at first, with the message `Blocked hostname detected`. Allow this one in the environment of its two containers, web and worker, then restart them:

```bash
LANGFUSE_LLM_CONNECTION_WHITELISTED_HOST=host.docker.internal
```

### From Phoenix

1. In the settings of Phoenix, add a custom provider of type **OpenAI**, with the **Chat Completions** API.
2. Give the address above as the **Base URL**, and the key of the gateway.
3. Add the Nadir name of your model.
4. Choose this provider and this model in your evaluator.

### From another tool

Look for an "OpenAI compatible" provider, and give it the same address, the same key and the Nadir name of your model.
