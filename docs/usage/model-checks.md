# What a model can do, and why it did not start

## The check after the first start

Two models of the same size can be very different: one uses tools well, another cannot. After the first start of a chat model, Nadir asks it a few short questions, and shows the result on the **Models** page: open the model, then look at **What it can do**.

| Line | What Nadir asks |
|------|-----------------|
| **Answers a question** | The capital of France, in one word |
| **Uses tools** | The weather in Paris, with a tool to call. The model must call it. The tool is not run |
| **Answers in a JSON format** | A city and its country, in a given format |
| **Reads images** | The colour of a red square. Only for a model that is started to read images |
| **Thinks before it answers** | A small question, with reasoning on |
| **Answers without thinking** | The first question, with reasoning off |

A [translation model](translation-models.md) only has one line, **Translates**: a word from English into French.

## How to read the result

- **Works**: the model gave the answer that Nadir expects.
- **Does not work**: the model answered something else, or an error. For **Thinks before it answers**, it often only means that the model was not made to think.
- **Not checked**: there was no clear answer in time, or no check yet.

It is only information. One short question each is not a full exam: a model can pass and still make mistakes in your work, or fail once and do well later. **Does not work** never blocks a request, and changes no option. To compare models seriously, use the [quality benchmarks](quality-benchmarks.md).

## When it runs

- After the first start of a chat model, once nobody has used the model for 10 seconds. A model that wakes up is not checked.
- It takes 60 seconds at most, and often only a few. If one of your requests comes through the gateway or the Playground, the check stops at once, and continues in the next quiet moment.
- It never wakes a model, and never keeps one awake. It is not shown on the Activity page.
- The result is kept until the files of the model, an option that matters (such as reasoning, the size of the context or a draft model) or the engine change. Then the model is checked at its next start.

**Check Again**, or **Check Now**, starts it when you want. To turn the automatic check off: **Settings → Models and memory → Check what a new model can do**.

!!! note
    An app that calls a model on its own port, and not through the gateway, is not seen by the check. Its request can then wait for the end of a question.

## For your apps

`GET /v1/models` gives the result for each name, [specialized models](specialized-models.md) included, in a field that other apps ignore:

```json
{
  "id": "qwen-code",
  "metadata": {
    "launch_mode": "TEXT",
    "nadir": {
      "capabilities": { "tools": true, "json": true, "reasoning": null, "images": false }
    }
  }
}
```

`true` means works, `false` does not work, and `null` not checked. A model started for text only always has `"images": false`. Models that do not chat do not have this field.

## When a model does not start { #when-a-model-does-not-start }

The page of the model shows the reason, the line of the log that says it, and what to do.

| Reason | What to do |
|--------|------------|
| **Not enough memory** | Turn off other models or close some apps, then try again. If it does not help, choose a smaller model |
| **Nadir does not know this kind of model yet** | Wait for a new version of Nadir, or get another version of the model in Discover |
| **Some files are missing or damaged** | Delete the model and its files, then get it again in Discover |
| **A part of Nadir is missing** | Install the last version of Nadir again |
| Another reason | Read the line, then open the log with **Show Log** |

When macOS stops a model by force (signal 9), Nadir says that the memory is not enough: it is the most common reason, not the only one.

The line hides the keys that Nadir recognizes, and keeps only the last part of each path. The full log can contain more: look at it before you share it.
