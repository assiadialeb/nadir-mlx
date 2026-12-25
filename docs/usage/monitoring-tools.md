# Monitoring tools

Follow your models in the monitoring tool that you already use: how many requests, how long they take, how many tokens, which errors. Nadir sends **measures**. It sends the questions and the answers only for the models that you choose.

It is off until you turn it on. Nadir does not install the tool. It can send to [several tools](#several-tools) at the same time.

| Tool | Tried with Nadir |
|---|---|
| [Langfuse](#langfuse) | Yes, version 4 on this Mac |
| [Phoenix](#phoenix) | Yes, version 23 on this Mac |
| [Grafana](#grafana) | Yes, version 13 with Tempo 3.1 on this Mac, directly and through Alloy 1.23. **Grafana Cloud: not tried** |
| [LangSmith](#langsmith) | **Not tried**: Nadir follows its documentation |
| [Opik](#opik) | **Not tried**: Nadir follows its documentation |
| [Another tool](#another-tool) | **Not tried**: it must accept OpenTelemetry messages |

## Turn it on

1. Open **Settings > Other tools > Monitoring tools**.
2. Choose your tool, then give its address and its keys.
3. Click **Test the Connection**. Nadir says what is wrong: the address, the key, or no answer. The test sends an empty message, without any measure.
4. Click **Save**, then turn on **Send to this tool**. The next request is sent.

The keys go to the macOS Keychain, under "Nadir MLX". Nadir never shows them again. If you change the tool or the address, Nadir forgets the keys and asks for them again: a key never goes to another address.

!!! warning "An address that starts with http://"
    Without `https://`, anyone on the way can read the key and all that Nadir sends. The page warns you when the address is not on this Mac.

## Several tools

Two teams can need two tools. In **Your tools**, click **Add a tool…**: five at most, and the same kind twice if you give them names. Each tool has its own address, its own keys, its own switch and its own choice of texts. A new tool always starts with **Measures only**, whatever the choices of the others.

For example, Langfuse for the developers, with the texts, and another tool for the operations team, with the measures only:

1. Connect Langfuse, name it `Developers`, and turn it on. In **What each model sends**, click **Send the Texts** for `qwen-support`.
2. Click **Add a tool…**, choose the tool of the operations team, name it `Operations`, and turn it on. Leave all the names on **Measures only**.

A request has the same trace identifier in all the tools: the two teams can speak of the same one. The private data are hidden once, in the same way for all. A tool that does not answer delays neither the others nor your apps.

## The measures

For each request that a model receives:

| Measure | Name in the message |
|---|---|
| Name of the model that the app asked for, [specialized](specialized-models.md) or not | `gen_ai.request.model` |
| Kind of request: chat, embeddings, image, speech… | `gen_ai.operation.name` |
| Tokens read, written and reused | `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens` |
| Time before the first word, for an answer sent word by word | `gen_ai.response.time_to_first_chunk` |
| Total time | start and end of the request |
| Result, and type of the error | `http.response.status_code`, `error.type` |

The name is the one of the **Models** page. If you did not choose one, it is the name of the folder of the model: choose another one if it must not leave this Mac. A name that Nadir does not know is not sent, because it is a text of the app. A request without the right gateway key is not sent either.

## Who uses the models

To follow what each customer uses, a tool can also receive who asked and what it costs. In **Who uses the models**, each tool has its own choice:

- **Nothing**: the choice of every new tool, and after an update.
- **Groups by name, people by number**: enough to follow the bill of each group. The number is the one of the person in Nadir.
- **Groups and people by name**: the name of a person is personal data. Tell the people before you send it to another tool.

The page shows to which address before you accept. If the address of the tool changes, the choice goes back to **Nothing**. The keys of the people never leave.

| What leaves | Name in the message |
|---|---|
| Group that is charged, person | `nadir.group`, `nadir.person`, `nadir.person.id` |
| Cost and currency, only when the model has a [price](prices-and-budgets.md) | `nadir.cost`, `nadir.currency` |
| Tokens read, reused and written | `nadir.usage.tokens_read`, `nadir.usage.tokens_cached`, `nadir.usage.tokens_written` |
| Images, characters spoken, seconds of recording | `nadir.usage.images`, `nadir.usage.characters`, `nadir.usage.seconds` |
| Requests counted, and whether Nadir guessed the tokens | `nadir.usage.requests`, `nadir.usage.is_estimate` |

These are the numbers of the [Usage page](usage.md). What the administrator uses has the person `Administrator` and the group `No group`. A person or a group that you rename has two names in the tool: the former one before the change, the new one after.

!!! warning "For an invoice, use the Usage page"
    The **Usage** page and its CSV file are the reference. A monitoring tool can miss requests: Nadir keeps 1,000 at most while the tool does not answer, in memory only. It also forgets them after some time: 62 days with the file for Grafana below.

## The texts

To follow if the answers are good, your tool needs to read them. Each name of a chat model has its own choice, in **What each model sends**:

- **Measures only**: the choice of every new name.
- **Measures and texts**: the conversation and the answer leave your Mac too. The page shows to which address before you accept. If the address of a tool changes, all the names go back to **Measures only** for this tool. If you go back to **Measures only**, the texts that still wait are forgotten: only their measures leave.

A [specialized model](specialized-models.md) can send its texts while its model does not. The **Other names** of a model follow its choice. Embeddings, reranking, images, speech and the old `/v1/completions` route send measures only.

!!! warning "No rule finds everything"
    Nadir hides what it knows how to find. A name, a postal address or a secret written in an unusual way leaves with the text. Choose a tool that you trust with your conversations.

| What | What leaves |
|---|---|
| Personal data and secrets | A mark such as `[EMAIL_1]`, always, even if the model has no [protection rule](protection-rules.md). Your exceptions do not count here |
| The other rules of the model | They apply to the copy too |
| A request that a rule refused | No text, its measures only |
| Rules that fail or cannot be read | No text, its measures only |
| Instructions of a specialized model | Nothing. If the model repeats them word for word, they are hidden. In its own words, Nadir cannot see it |
| Reasoning of the model, descriptions of the tools | Nothing |
| Images, sounds, files, text documents | Their kind and their size |
| Instructions of the app, earlier messages, what tools receive and answer | Sent, with the private data hidden |

The request itself does not change: the model and your app see the same thing as before.

An answer sent word by word leaves once, after its end. The conversation and the answer have 32,000 characters each at most. Above that, Nadir keeps the last messages, cuts the text, and says it in its place.

## Follow a conversation, and give an opinion

An app can add the identifier of its conversation to its requests. The tool then groups the messages. Nadir sends it with the texts only, and never if it holds personal data. It has 200 characters at most.

Each answer has the identifier of its trace, with or without the texts. With it, the app can send the opinion of its user to the tool itself.

```bash
curl -i http://127.0.0.1:11380/v1/chat/completions \
  -H "Authorization: Bearer $NADIR_GATEWAY_API_KEY" \
  -H "Content-Type: application/json" \
  -H "X-Nadir-Conversation-Id: support-42" \
  -d '{"model": "qwen-support", "messages": [{"role": "user", "content": "Hello"}]}'
```

The answer holds a line such as `x-nadir-trace-id: a3a87d5c0f8c4d0682ebe2f91c5ab32d`.

## When the tool does not answer

Your apps see no difference: Nadir sends the measures after the answer. For each tool, it keeps up to 1,000 measures and tries again. After that, it drops the oldest ones. The page shows how many were sent, wait or are lost, and why. The measures that wait are in memory: they are lost if Nadir stops.

## Langfuse

- **Address:** the one that you open in your browser, for example `http://localhost:3000` or `https://cloud.langfuse.com`.
- **Keys:** in Langfuse, open the settings of the project, then **API Keys**. Copy the public key and the secret key.

Each request is a *generation*, in **Tracing**.

## Phoenix

- **Address:** the one that you open in your browser, for example `http://localhost:6006`.
- **Key:** only if Phoenix asks people to sign in. Create it in the settings of Phoenix, under **API Keys**.
- **Project:** the project of Phoenix that receives the requests.

## Grafana

Grafana shows what other programs keep. Nadir sends **traces**, one for each request, and Tempo keeps them. Nadir sends no Prometheus metrics: the dashboard computes its figures from the traces.

- **Address:** the one where Tempo or Alloy receives OpenTelemetry over HTTP, for example `http://localhost:4318`. It is not the one that you open in your browser.
- **Key:** only if your server asks for one.
- **Grafana Cloud** (not tried: these values come from its documentation): in your Grafana Cloud account, open the details of your stack, then **OpenTelemetry**. Copy the address (`https://otlp-gateway-…grafana.net/otlp`), the number of the instance and the key.

### Install Grafana on this Mac

With Docker, download [nadir-grafana.yml](../assets/nadir-grafana.yml), [nadir-grafana-dashboard.json](../assets/nadir-grafana-dashboard.json) and [nadir-grafana-customers.json](../assets/nadir-grafana-customers.json) in the same folder, then:

```bash
docker compose -f nadir-grafana.yml up -d
```

The dashboards are at `http://localhost:3030/d/nadir-models` and `http://localhost:3030/d/nadir-customers`. Only this Mac can open them, without a password. Tempo keeps the requests for 62 days.

Your company already has Grafana and Tempo? In Grafana, open **Dashboards > New > Import**, give the file of a dashboard, and choose your Tempo at the top of the dashboard.

!!! note "Longer than one day"
    By default, Tempo refuses a graph of more than 24 hours. The file above allows 62 days, and keeps the requests as long. On another server, change `query_frontend.metrics.max_duration` and `overrides.defaults.compaction.block_retention` in the settings of Tempo.

### What the dashboard shows

For each model: requests, errors, total time, time before the first word, tokens read, written and reused, and requests refused by the [protection rules](protection-rules.md). It works with **Measures only** and never needs the texts. The last minute appears when it is complete.

### What each customer uses

The dashboard **Nadir: customers** shows, for each group, person and model: cost, requests, tokens read, reused and written, and total time. It opens on the current month. It stays empty until you choose what to send in [Who uses the models](#who-uses-the-models), and it does not show what was used before.

To see one customer, write the name of the group at the top, in **Group**. `.*` means all of them. If you changed the currency, look at the periods before and after apart: the tables add up both.

### Example of an alert

To know when more than 5 requests fail in 5 minutes, open **Alerting > Alert rules > New alert rule** in Grafana, choose Tempo, the last 5 minutes, and this query:

```text
{ resource.service.name = "nadir" && status = error } | count_over_time() with (exemplars=false)
```

Then reduce it with **Sum** and give the threshold **is above 5**. Without `with (exemplars=false)`, Grafana cannot read the answer. If you add up tokens, keep only the requests that have some, or the total is wrong:

```text
{ resource.service.name = "nadir" && span.gen_ai.usage.output_tokens != nil } | sum_over_time(span.gen_ai.usage.output_tokens) with (exemplars=false)
```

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

### Example: grade the answers of a model

Here, Langfuse runs in Docker on this Mac. The specialized model `qwen-support` answers your customers, and another model of Nadir, named `judge`, grades its answers.

1. In Nadir, connect Langfuse, then click **Send the Texts** for `qwen-support`. Leave `judge` on **Measures only**: if not, its own requests would be graded in turn, without end.
2. Allow `host.docker.internal` in Nadir and in Langfuse, and add the LLM connection, as above, with the custom model `judge`.
3. In Langfuse, create an evaluator of type **LLM as a judge**. Choose the connection and `judge`, a grade from 0 to 1, and this prompt:

    ```text
    Conversation: {{question}}
    Answer: {{answer}}
    Give a grade from 0 (bad) to 1 (good) to the answer, and why.
    ```

4. Link `question` to the **input** and `answer` to the **output**.
5. Add a rule that runs it on the new requests whose model is `qwen-support`.

Ask something to `qwen-support`. Its request appears in Langfuse, then its grade, after less than a minute in our trial.

!!! warning "A model that grades can be wrong"
    It can give a good grade to a wrong answer, or the reverse. In our trial, one gave a good grade to an empty answer. Read some grades yourself before you trust them, and do not decide anything important on them alone.

With Phoenix, create an evaluator on the project in the same way, with the filter `llm.model_name == 'qwen-support'`, and link the fields to `input` and `output`.

### From another tool

Look for an "OpenAI compatible" provider, and give it the same address, the same key and the Nadir name of your model.
