# Usage

See who uses which model, how much, and when. Nadir counts the requests of your apps. It never keeps the questions or the answers.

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

## The chart

1. Choose the period: **Day**, **Month**, **Year** (January to December), **12 months** (the last ones) or **Dates…**. The arrows go to the one before or after. A day is shown by hour, a month by day, a year by month.
2. Choose what to count: **Cost** (when a [price](prices-and-budgets.md) is set), **Tokens**, **Requests**, and **Images**, **Characters** or **Recordings** when there are some.
3. Choose **Each day** for a column a day, or **Since the 1st** for the total that grows during the month.

The three largest models have a colour, the others are together in grey. Choose **People and apps** or **Groups** under the chart to compare them instead. Under **Tokens**, **Read and written apart** shows what comes from the cache.

**To follow one person, one group or one model**, click its name in the table, or choose it in the menus. With [several Macs](several-macs.md), choose a Mac there too. **Show all** goes back.

**To see a budget in the chart**, choose the person or the group, this month, and **Since the 1st**. A dashed line shows the budget. A budget in money is in **Cost**, a budget in tokens in **Tokens**.

**Numbers of the chart**, under it, gives each column as text. **Export as CSV** gives the same selection in a file for a spreadsheet, with one line for each day, person, key, group and model.

The hours and the days follow the clock of the Mac.

## When somebody leaves

When you remove a person, what they used stays in the totals under **Removed person**, without their name. The same is true for a removed group.

## How long it is kept

After 13 months, the lines of each day become totals: one for each person, key, group and model. The chart of such a day cannot show its hours any more. To change this time: **Settings**, **Advanced**, **Keep the detail of the usage**.

## If Nadir stops

The lines wait in memory for one second at most, then they are written together. If Nadir crashes, the requests of the last seconds can be missing, and so can an answer that was not finished.

If the database refuses the lines, Nadir keeps them, tries again every second, and says it on this page. Do not stop Nadir before the message goes away.
