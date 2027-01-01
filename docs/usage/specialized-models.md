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
4. Write the instructions. Under **Settings**, you can also choose the temperature, the longest answer, the reasoning, whether Nadir [summarizes long conversations](nadir-gateway.md#long-conversations), and whether it [gives the date](#give-the-date).
5. **Save**. The next request uses it: the model does not restart.

**Reasoning** has the same choices as in the options of the model. **Same as the model** follows these options, and the window says what they are. To keep quick answers by default, leave it **Off** in the options and choose **On** for one name: the model is loaded once. The **Longest reasoning** of the options applies to this name too.

A name needs instructions, a skill, a server of tools or at least one setting. A model can have 20 specialized models.

## Add skills

Under the instructions, tick the [skills](tools-and-skills.md#skills) that this name must follow. They apply to every request with this name: in the Playground, and for the apps that use the API.

- The window shows how many tokens they take, and how many the model can read. They are sent with each request: choose only those it needs.
- The model reads your instructions first, then the skills, then the instructions of the app.
- When you change a skill, the next request uses its new text. Nothing restarts.
- A skill that is off or removed no longer applies: the apps still get answers, without it. The Skills page says which names use a skill, and warns you before you remove it.
- With several Macs, the main Mac adds the skills, whichever Mac answers.

The original name of the model has no skill. To give some to all your apps, create a specialized model and use its name.

## Give the date

A model does not know which day it is. Under **Settings**, turn on **Give it the date**: Nadir adds a line to the instructions of each request, such as "Today is Monday 28 December 2026 (Europe/Paris)."

- It works with every model that chats, even one that cannot use tools.
- The date and the time zone are those of the Mac that receives the request.
- The line does not hold the hour: it changes once a day, so the model does not have to read a long conversation again. For the hour, tick the [basic tools](tools-and-skills.md#basic-tools).

## Add tools

A name can also act: read your notes, search a site, add an event. Under **Tools**, tick the [basic tools](tools-and-skills.md#basic-tools) and the [MCP servers](tools-and-skills.md#tools) that it can use. This part shows when the model can use tools. Only an administrator can change it.

The app has nothing to do: it asks a question, Nadir runs the tools that the model chooses, and the app gets the answer.

- **Only the tools allowed on the Tools page** can serve, with the basic tools. Those that manage Nadir never do.
- **Those that can change something are off.** Nobody can approve an action during a request. To accept them for this name, turn on **Let it change things without asking**: the window gives the list.
- **For one question**: 10 actions and about 5 minutes at most, and 20,000 characters of each result. The model then answers with what it has.
- **An app that has its own tools** keeps them. When it uses the same name for a tool, its own is used. When it chooses a tool itself, or none, those of Nadir do not serve.
- **The [protection rules](protection-rules.md)** of the name read what the tools give. A value that a rule hides from the model is hidden from the tools too.
- **With streaming**, the app may show a few words that the model writes before an action, then the answer.
- **The tokens** of an answer are those of all its steps.
- **With several Macs**, the main Mac runs the tools, whichever Mac answers. Each Mac keeps its own choice for its own apps.

**Activity** shows each action to the administrators: who asked, which tool, how long and whether it worked. It keeps the last 1,000, never what was sent or received.

!!! warning "Everybody who uses this name acts with your accounts"
    The basic tools use no account. An added server only knows Nadir, not the person who asks. All those who can use this name can read what its tools read. A text that a tool gives can also try to command the model. Prefer tools that only read, and accounts with few rights.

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

With a [translation model](translation-models.md#one-name-for-each-pair-of-languages), there are no instructions to write: you choose the two languages.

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
