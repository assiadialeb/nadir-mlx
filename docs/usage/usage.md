# Usage

See who uses which model, and how much. Nadir counts the requests of your apps. It never keeps the questions or the answers.

**Usage** is in the sidebar when there are [people](people-and-keys.md).

## What is counted

One line for each request that reached a model: the date, the person, the key, the name of the model that the app asked for, and the amounts.

| Kind of model | Counted in |
|---|---|
| Text and images read by a model, embeddings, reranking | Tokens read, those among them that came from the cache, tokens written |
| Images made | Images |
| Voice | Characters spoken |
| Transcriptions | Seconds of the recording |

- The thoughts of a model that reasons are among the tokens written.
- Nadir adds some text of its own, such as the instructions of a [specialized model](specialized-models.md). The model reads it, so it is among the tokens read.
- A request that is refused is not counted. If the app leaves before the end, what was read and written is counted.
- Your own key and the Playground count as **Administrator**, with **No group**.
- An [overnight job](gateway-runbooks/batch.md) counts for the person who sent it.
- [Benchmarks](quality-benchmarks.md) and the checks of Nadir are not counted.

## Estimates

The number of tokens comes from the model. When it gives none, Nadir makes an estimate, and the page says for how many requests:

- when an answer is interrupted, or ends on a stop word that Nadir looks for itself;
- for embeddings and reranking;
- for a streamed answer, if you turned the measures of the gateway off (`NADIR_GATEWAY_TELEMETRY_ENABLED=false`).

## The group that is charged

A request counts for the **main group** that the person has at that moment. If you change their main group later, the past lines do not move.

## Look at a period

Choose the period, a person, a group or a model above the tables. **Export as CSV** gives the same selection in a file for a spreadsheet, with one line for each day, person, key, group and model.

To see costs, and to limit them, read [Prices and budgets](prices-and-budgets.md).

## When somebody leaves

When you remove a person, what they used stays in the totals under **Removed person**, without their name. The same is true for a removed group.

## How long it is kept

After 13 months, the lines of each day become totals: one for each person, key, group and model. To change this time: **Settings**, **Advanced**, **Keep the detail of the usage**.

## If Nadir stops

The lines wait in memory for one second at most, then they are written together. If Nadir crashes, the requests of the last seconds can be missing, and so can an answer that was not finished.

If the database refuses the lines, Nadir keeps them, tries again every second, and says it on this page. Do not stop Nadir before the message goes away.
