# Protection rules

Rules that read what your apps send to a model, and what it answers. They can hide an email address, refuse a password, or stop a request that is too long. All of them are off until you choose them.

!!! warning "They lower the risk, they do not remove it"
    The rules look for known shapes. They do not understand the text: a name, a postal address or a secret written in an unusual way is not found. Use them with your other precautions, not in place of them.

## Turn them on

1. Open **Protection**. The first table has a line for each name of your chat models, [specialized models](specialized-models.md) included.
2. Turn on the rules that you want for this name. The next request uses them: the model does not restart.
3. Paste an example in **Try**, to see what the rules find. No model reads this text, and Nadir does not keep it.

Each specialized model has its own choice. A new one starts with the rules of its model. The **Other names** of a model always follow its rules.

## The four ready-made rules

| Rule | What it finds | At first |
|---|---|---|
| **Personal data** | Email addresses, phone numbers, IBAN, bank cards, French social security numbers | Hidden in the question |
| **Secrets** | Known API keys, passwords after a word such as `password:`, private keys, and your own formats | Hidden in the question |
| **Forbidden words** | The words of your list. Without a list, it does nothing | Refused in the question and the answer |
| **Size of the request** | A question longer than the limit | Refused over 200,000 characters |

IBAN, bank cards and social security numbers have control digits. Nadir checks them, so an order number is rarely taken for a card.

The settings of a rule are the same for all the models that use it.

## Add your own rules

A rule of your own has its name, its actions and its switch for each model, apart from the four others. For example, to keep your customer numbers from the model:

1. In **Protection**, under **Your own rules**, choose **Add a Rule**.
2. Name it `Customer number`.
3. In **Formats**, write `CUST-####`. In **Words**, you can add the names of some customers, one per line.
4. Keep **Hide** in the question and **Do nothing** in the answer, then choose **Add**.
5. Paste `Is CUST-1234 late?` in **Try**: the number is found by *Customer number*.
6. In the first table, turn on *Customer number* for each model that needs it. A new rule is off everywhere.

The model now reads `Is [CUSTOMER_NUMBER_1] late?`, and your app gets `CUST-1234` back in the answer. The mark comes from the name of the rule, without accents. Two rules cannot give the same mark.

### Start from an example

Under **Your own rules**, **Examples ready to use** has rules that you only have to adapt. **Use…** fills in the form. Change what you want, then choose **Add**: nothing is saved before.

| Example | What it finds | To change |
|---|---|---|
| **Customer number** | `CUST-1234` | The start of your numbers |
| **Invoice or order** | `INV-2026-0042`, `ORD-…`, `FAC-…`, `CMD-…` | The starts that you use |
| **Project names** | The names that you write | Your names |
| **Company numbers** | French SIRET and VAT numbers, without spaces | Nothing |
| **Internal network** | `192.168.1.20`, `10.0.0.5`, `server.local` | Nothing |
| **Dates** | `14/07/1989`, `1989-07-14` | Nothing |
| **Confidential document** | Marks such as *internal use only*. The request is refused | Your marks |
| **Attempt to divert the model** | The best-known sentences, such as *ignore previous instructions*. It is noted in Activity | Nothing |

### Write a format

Copy one of your numbers, and write `#` in place of each digit that changes: `CUST-1234` becomes `CUST-####`. When the length changes too, write `*` in place of the end: `CUST-*`.

| In a format | It finds |
|---|---|
| `#` | One digit, from 0 to 9 |
| `*` | Any run of letters, digits, `-` and `_`. Only one in a format |
| A letter, a digit, or one of `_ . / : + = -` | Itself, with the same capitals |

A format must have at least two fixed characters, or three `#`: without them, it would find too many things. It has no space. A word can have spaces and any sign, and capitals do not count. Both are found alone, not inside a longer word: a word is not found in a sentence written without spaces, as in Chinese.

You can have 20 rules, with 200 lines in each and 200 characters in a line.

To change or rename a rule, open it on the same page. The models that use it keep it. **Delete This Rule** says which models use the rule, then removes it from them.

If two rules find the same text, the strongest action wins: refuse, then hide, then note.

## What a rule can do

| Action | Result |
|---|---|
| **Do nothing** | This direction is not read |
| **Note in Activity** | The request continues. **Activity** shows that the rule found something |
| **Hide** | The value is replaced: see below |
| **Refuse** | The app receives an error with a message |

In **Activity**, the Protection column gives the name of the rule, never the value. The value is not in the logs either.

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
