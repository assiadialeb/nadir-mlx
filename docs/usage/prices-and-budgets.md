# Prices and budgets

Share the cost of your Mac between your teams, and limit what each person or team can use in a month. You need [people and groups](people-and-keys.md) first. Your own key has no budget and no limit.

## Give a price to a model

Open **Usage**, then **Prices**. In **People**, the link **prices of the models** under each budget opens the same page.

The models are in groups, one for each kind:

| Kind of model | Price for |
|---|---|
| Chat, also with images to read | 1 million tokens read, read from the cache, and written |
| Embeddings and reranking | 1 million tokens read |
| Images | 1 image |
| Voice | 1 million characters |
| Transcriptions | 1 hour of recording |

- An empty price is free. If you give a price to the tokens read and none to the cache, those from the cache are free.
- A [specialized model](specialized-models.md) has the price of its model. To give it its own, fill in its line. Its empty prices are then free.
- A new price is for the next requests. Past costs never change.
- A price belongs to a name. If you rename a model, write its price again.

The currency is the euro. If you change it, nothing is converted: the prices, the budgets and the past costs keep their numbers.

Nadir rounds nothing for each request. The page shows cents, and the CSV file has the exact cost.

## Give the prices and the costs to your apps

An app can read the price of a model, and what each of its requests cost. There is nothing to turn on: give a price to the model.

**The price.** `GET /v1/models` adds `pricing` to each chat model that has a price:

```json
{
  "id": "support",
  "object": "model",
  "pricing": {
    "currency": "EUR",
    "prompt": "0.0000002",
    "completion": "0.0000008",
    "input_cache_read": "0.00000002"
  }
}
```

- These prices are for **one token**, as in the list of OpenRouter, which many apps can read. Multiply them by 1,000,000 to find those of the **Prices** page. OpenRouter counts in dollars: read `currency`, which is yours.
- `prompt` is for the tokens read, `input_cache_read` for those from the cache, and `completion` for those written.
- `"0"` is free. Without a price, there is no `pricing`: the app then knows that nobody chose a price.
- A [specialized model](specialized-models.md) gives its own price, or that of its model.
- A key only sees the prices of the models that it can use.

**The cost.** The answers of `/v1/chat/completions`, `/v1/completions`, `/v1/responses` and `/v1/embeddings` add `cost` and `currency` to `usage`:

```json
"usage": {
  "prompt_tokens": 1000,
  "completion_tokens": 500,
  "total_tokens": 1500,
  "prompt_tokens_details": {"cached_tokens": 600},
  "cost": 0.000492,
  "currency": "EUR"
}
```

- It is the cost that the **Usage** page counts for this request. When Nadir also [wrote a summary](nadir-gateway.md) of a long conversation, or [ran tools](tools-and-skills.md), all of it is in the cost.
- In a streamed answer, it comes at the end, with the count of the tokens. On `/v1/chat/completions` and `/v1/completions`, ask for it with `"stream_options": {"include_usage": true}`.
- Without a price, these two fields are not there.
- The Anthropic and Ollama APIs do not give the cost.

## Give a budget

In **People**, open the line of a person or of a group, and fill in **Budget for a month**.

- The budget is in money or in tokens. Tokens are those read and written, with those from the cache. Images, voice and transcriptions have no tokens: use money for them.
- **Then warn in Usage** refuses nothing: the Usage page shows it. This is the default.
- **Then refuse the requests** refuses the next ones until the first day of the next month, on the clock of the Mac.
- The budget of a group counts what is charged to it: the people of whom it is the [main group](people-and-keys.md#the-main-group).
- When a person and their group both have a budget, the first one reached applies.

The Usage page warns from 80 % of a budget, and at 100 %.

!!! note "A budget can be passed a little"
    An answer that has started is never cut. Nadir looks at the budget again every second or so. The requests sent just before the limit, or at the same moment, are accepted.

## Limit the requests at once

**Requests at the same time**, in the line of a person, stops one app from taking all the places. Above this number, the request is refused at once. The app can try again after the time given in `Retry-After`.

[Overnight jobs](gateway-runbooks/batch.md) do not count here: they already give way to the other requests. They follow the budget.

## A full example

The Support team uses `support`. You want it to cost 30 euros a month at most.

1. In **Prices**, for `support`: **Read** 0.20, **From the cache** 0.02, **Written** 0.80.
2. In **People**, open the group Support: **Budget for a month** 30, EUR, **Then refuse the requests**.

A request reads 1,000 tokens, of which 600 come from the cache, and writes 500. It costs:

| Tokens | Price for 1 million | Cost |
|---|---|---|
| 400 read | 0.20 | €0.000080 |
| 600 from the cache | 0.02 | €0.000012 |
| 500 written | 0.80 | €0.000400 |
| **Total** | | **€0.000492** |

At 24 euros, the Usage page warns. At 30 euros, the app receives an error 429:

```json
{
  "error": {
    "message": "The budget of your group for this month is used up. It starts again on 1 January 2027.",
    "type": "insufficient_quota",
    "code": "insufficient_quota"
  }
}
```

Each API has its own format:

| API | Budget used up | Too many requests at once |
|---|---|---|
| OpenAI | type `insufficient_quota` | type `rate_limit_error`, code `rate_limit_exceeded` |
| Anthropic | type `rate_limit_error` | type `rate_limit_error` |
| Ollama | the message, as a text in `error` | the same |

Above the budget, the answer has the header `x-should-retry: false`, so the OpenAI and Anthropic libraries do not send the request again. A model that sleeps is not woken up.
