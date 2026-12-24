# Protection rules

Rules that read what your apps send to a model, and what it answers. They can hide an email address, refuse a password, or stop a request that is too long. All of them are off until you choose them.

!!! warning "They lower the risk, they do not remove it"
    The rules look for known shapes. They do not understand the text: a name, a postal address or a secret written in an unusual way is not found. Use them with your other precautions, not in place of them.

## Turn them on

1. Open **Protection**. The first table has a line for each name of your chat models, [specialized models](specialized-models.md) included.
2. Turn on the rules that you want for this name. The next request uses them: the model does not restart.
3. Paste an example in **Try**, to see what the rules find. No model reads this text, and Nadir does not keep it.

Each specialized model has its own choice. A new one starts with the rules of its model. The **Other names** of a model always follow its rules.

## The four rules

| Rule | What it finds | At first |
|---|---|---|
| **Personal data** | Email addresses, phone numbers, IBAN, bank cards, French social security numbers | Hidden in the question |
| **Secrets** | Known API keys, passwords after a word such as `password:`, private keys, and your own formats | Hidden in the question |
| **Forbidden words** | The words of your list. Without a list, it does nothing | Refused in the question and the answer |
| **Size of the request** | A question longer than the limit | Refused over 200,000 characters |

IBAN, bank cards and social security numbers have control digits. Nadir checks them, so an order number is rarely taken for a card.

The settings of a rule are the same for all the models that use it.

## What a rule can do

| Action | Result |
|---|---|
| **Do nothing** | This direction is not read |
| **Note in Activity** | The request continues. **Activity** shows that the rule found something |
| **Hide** | The value is replaced: see below |
| **Refuse** | The app receives an error with a message |

In **Activity**, the Protection column gives the rule, never the value. The value is not in the logs either.

## How a value is hidden

In the question, `paul@example.com` becomes `[EMAIL_1]`. The model reads only this mark. If it writes the mark in its answer, Nadir puts the real address back before your app receives it. The link between the two is kept in memory during the request, then forgotten.

In the answer, a value that the model writes itself is replaced by `[EMAIL]`, and your app does not see it.

!!! note "Tools receive the mark"
    When a model calls a tool, the tool receives `[EMAIL_1]`, not the address: a tool can send it out of your Mac. A tool that needs the real value fails, and the model is told why so that it can say it. For an agent that must send emails, use a name without this rule, or add an exception.

## When a request is refused

The app receives an error in the format of its API, with status 400 and the code `protection_blocked` where the format has a code. If the answer had already started, the error comes at the end of the stream.

The message names every kind of value found, never the value, and where it is: the question, an earlier message, the instructions of the app or the result of a tool.

Most apps send the whole conversation with each question. A blocked question that stays in it blocks the next ones too: remove it, or start a new conversation. The Playground does it for you: a blocked question stays on screen, but is not sent with the next ones. **Try Again** sends it once more, after you change a rule for example.

If a rule fails, or if its settings cannot be read, the request is refused too, with status 500. Nothing passes without being checked.

If you connect a [monitoring tool](monitoring-tools.md) and choose to send it texts, personal data and secrets are always hidden there, with or without these rules.

## What is not read

- images, sound and files that are not text;
- the descriptions of the tools that an app declares;
- embeddings, reranking, image generation and speech;
- a model called on its own port, without the gateway.

The old `/v1/completions` route, and the probabilities of words (`logprobs`) when a rule reads the answer, are refused for a protected name.

[Batches](gateway-runbooks/batch.md) follow the rules of the model when they run. The file that your app sent stays on this Mac as it is.
