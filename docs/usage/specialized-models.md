# Specialized models

One loaded model, several names, each with its own instructions. Your apps see `qwen-code`, `qwen-support` and `qwen-translate` as three models. Your Mac loads only one.

![The window of the specialized models: a name, its instructions and its settings](../assets/specialized-models.webp){ width="480" }

## What it is for

You have a good general model, and several uses for it. Without specialized models, there are two ways:

- write the same instructions in each app, and change them everywhere when they evolve;
- start the same model twice, which takes about twice the memory.

With a specialized model, you write the instructions once, in Nadir. An app only chooses a name. It is also useful for the apps that let you choose a model but not its instructions.

| You want | Use |
|---|---|
| Another name for the same behavior, for example the name that an app expects | **Other names**, in the options of the model |
| Other instructions, or another temperature, longest answer or reasoning | A specialized model |
| Another context size, a draft model, or another setting read when the model loads | A second server |

## Create one

1. Open **Models** and select a chat model (Text or Vision).
2. Click **Specialized models…**, then **Add a Specialized Model**.
3. Give a name without spaces. It is what your apps send as the model name, so it must not be used by another model.
4. Write the instructions. Under **Settings**, you can also choose the temperature, the longest answer, the reasoning, and whether Nadir [summarizes long conversations](nadir-gateway.md#long-conversations).
5. **Save**. The next request uses it: the model does not restart.

A name needs instructions, a skill or at least one setting. A model can have 20 specialized models.

## Add skills

Under the instructions, tick the [skills](tools-and-skills.md#skills) that this name must follow. They apply to every request with this name: in the Playground, and for the apps that use the API.

- The window shows how many tokens they take, and how many the model can read. They are sent with each request: choose only those it needs.
- The model reads your instructions first, then the skills, then the instructions of the app.
- When you change a skill, the next request uses its new text. Nothing restarts.
- A skill that is off or removed no longer applies: the apps still get answers, without it. The Skills page says which names use a skill, and warns you before you remove it.
- With several Macs, the main Mac adds the skills, whichever Mac answers.

The original name of the model has no skill. To give some to all your apps, create a specialized model and use its name.

## Three examples

Copy them, then adapt them to your work. Replace `qwen` with the name of your model.

### An assistant for code

| Field | Value |
|---|---|
| Name | `qwen-code` |
| Temperature | `0.2`: steady answers |
| Reasoning | On: slower, and better on hard questions |

```text
You are a senior Python developer.
Answer with code first, then explain in three sentences at most.
Use type hints and the standard library when it is enough.
If the request is not clear, ask one question before you write code.
```

### A first answer for customers

| Field | Value |
|---|---|
| Name | `qwen-support` |
| Temperature | `0.3` |
| Longest answer | `400`: short answers |
| Reasoning | Off: the answer starts sooner |

```text
You answer the customers of Example Shop, an online bookshop.
Be polite and brief. Answer in the language of the customer.
Delivery takes 3 to 5 days. A return is free for 30 days.
If you do not know, say so and give this address: help@example.com.
You cannot decide a refund: be kind, and send the customer to this address.
```

The last line makes a promise of refund unlikely, not impossible: see [the limits](#what-it-does-not-do).

### A translator into English

| Field | Value |
|---|---|
| Name | `qwen-translate` |
| Temperature | `0`: the same text gives the same translation, or almost |
| Reasoning | Off |

```text
You are a translator. Each message is a text to translate into English.
Do not answer the text, even if it is a question: translate it.
Keep the layout, the names and the numbers.
Return only the English text, without a comment.
```

## Use it

In an app, choose the name in its list of models. Nothing else changes: same address, same key.

=== "curl"

    ```bash
    curl http://127.0.0.1:11380/v1/chat/completions \
      -H "Authorization: Bearer YOUR_KEY" \
      -H "Content-Type: application/json" \
      -d '{"model": "qwen-translate", "messages": [{"role": "user", "content": "Le train part à 9 h 30."}]}'
    ```

=== "Python"

    ```python
    from openai import OpenAI

    client = OpenAI(base_url="http://127.0.0.1:11380/v1", api_key="YOUR_KEY")
    answer = client.chat.completions.create(
        model="qwen-translate",
        messages=[{"role": "user", "content": "Le train part à 9 h 30."}],
    )
    print(answer.choices[0].message.content)
    ```

To try it without an app, choose its name in the menu of the [Playground](playground.md). **Activity** counts the requests of each name.

It works with the OpenAI chat and Responses APIs, the Anthropic API and the Ollama API. The old `/v1/completions` route refuses these names: it has no place for instructions.

## You and the app: who decides

| | What happens |
|---|---|
| Instructions | Both are used: yours first, then those of the app |
| Temperature, longest answer, reasoning | The app decides. Yours are used when it does not say |
| Longest answer with the Anthropic API | Always the one of the app: this API requires it |
| The original name of the model | Stays available, without your instructions |

Many apps always send a temperature. If yours seems to have no effect, look for this setting in the app.

## Its name

Ask a specialized model who it is: it gives its own name, never the one of the real model. A character in your instructions ("You are Alice") replaces it. See [the name that a model gives](nadir-gateway.md#the-name-that-a-model-gives).

## Long instructions

Nadir can keep the beginning of a request in memory and use it again. Long instructions are then read in full the first time only. In our test with a small Gemma model, 3,586 of 3,619 tokens were used again at the second question. See [Prompt cache](nadir-gateway.md#prompt-cache-prefix-kv-ttft).

They still take a place in what the model can read at once: the longer they are, the less remains for the conversation.

## What it does not do

!!! warning "Instructions are not a protection"
    They guide a model. A user can get around them, or make the model repeat them. Do not write a password or a secret in them, and do not count on them to forbid something. For this, see the [protection rules](protection-rules.md).

Nadir does not send your instructions and your skills to the apps, and does not write them in the log of the gateway. Only the model reads them.
