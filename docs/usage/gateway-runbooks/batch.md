# Overnight jobs (batch)

Send hundreds of questions in one file, and get all the answers in another file. Nadir works on them in the background, and people who chat at the same time go first.

It works like the Batch API of OpenAI: an app or a library made for it only needs the address of Nadir. Nothing leaves your Macs.

!!! note "What it can do"
    - Chat models only: `/v1/chat/completions`, text and images. The specialized models work too, with their instructions, skills and [protection rules](../protection-rules.md).
    - Nadir does one job at a time, with several questions of this job together.

## Before you start

- **Nadir is open**, and stays open during the job. In **System Settings** of the Mac, prevent the automatic sleep.
- **The name of the model**, as the **Models** page shows it. The model must run, or start on demand.
- **Your key**, if Nadir asks for one. Each [person](../people-and-keys.md) sees only their own files and jobs, and can use only their own models.

The examples use the address `http://127.0.0.1:11380` on the Mac of Nadir. From another computer, use the address of this Mac.

## 1. Write the file

One question for each line, in a text file named `questions.jsonl`:

```json
{"custom_id": "review-1", "method": "POST", "url": "/v1/chat/completions", "body": {"model": "my-model", "messages": [{"role": "user", "content": "Is this review positive? Great product."}]}}
{"custom_id": "review-2", "method": "POST", "url": "/v1/chat/completions", "body": {"model": "my-model", "messages": [{"role": "user", "content": "Is this review positive? It broke after two days."}]}}
```

- `custom_id`: your own reference. The answers do not always come in the same order: this is how you find each one again.
- `body`: the same as for a normal question to the API, with the temperature, the JSON format and so on. `stream` is ignored.

## 2. Send it

=== "Python"

    With the OpenAI library (`pip install openai`):

    ```python
    import time
    from openai import OpenAI

    nadir = OpenAI(base_url="http://127.0.0.1:11380/v1", api_key="YOUR-NADIR-KEY")

    with open("questions.jsonl", "rb") as questions:
        file = nadir.files.create(purpose="batch", file=questions)
    job = nadir.batches.create(
        input_file_id=file.id, endpoint="/v1/chat/completions", completion_window="24h"
    )

    while job.status not in ("completed", "failed", "cancelled"):
        time.sleep(10)
        job = nadir.batches.retrieve(job.id)
        print(job.status, job.request_counts)

    if job.output_file_id:
        nadir.files.content(job.output_file_id).write_to_file("answers.jsonl")
    if job.error_file_id:
        nadir.files.content(job.error_file_id).write_to_file("errors.jsonl")
    ```

=== "Terminal"

    Write your key once for this window, or any word if Nadir asks for none:

    ```bash
    NADIR_KEY=your-key
    ```

    Send the file. The answer gives its `id`, which starts with `file-`:

    ```bash
    curl http://127.0.0.1:11380/v1/files \
      -H "Authorization: Bearer $NADIR_KEY" \
      -F purpose=batch \
      -F file=@questions.jsonl
    ```

    Start the job with this `id`. The answer gives the `id` of the job, which starts with `batch_`:

    ```bash
    curl http://127.0.0.1:11380/v1/batches \
      -H "Authorization: Bearer $NADIR_KEY" \
      -H "Content-Type: application/json" \
      -d '{"input_file_id": "file-…", "endpoint": "/v1/chat/completions"}'
    ```

    See where it is:

    ```bash
    curl http://127.0.0.1:11380/v1/batches/batch_… \
      -H "Authorization: Bearer $NADIR_KEY"
    ```

    Get the answers, with the `output_file_id` of the job:

    ```bash
    curl http://127.0.0.1:11380/v1/files/file-…/content \
      -H "Authorization: Bearer $NADIR_KEY" -o answers.jsonl
    ```

## 3. Follow it

| `status` | What it means |
|---|---|
| `validating` | It waits. Nadir looks for new jobs every 15 seconds, and does the oldest first |
| `in_progress` | It runs. `request_counts` gives the number of questions done |
| `completed` | Every question was asked. Look at `failed` in `request_counts`: some may have had an error |
| `failed` | The job could not run, or Nadir stopped. `errors` says why |
| `cancelling`, then `cancelled` | You stopped it |

The answers are written one after the other: you can get the file before the end.

## 4. Read the answers

Each line of `answers.jsonl` has your `custom_id`, and the answer in `response.body`, as the chat API gives it:

```python
import json

with open("answers.jsonl", encoding="utf-8") as answers:
    for line in map(json.loads, answers):
        print(line["custom_id"], line["response"]["body"]["choices"][0]["message"]["content"])
```

The questions with an error are in the other file, `error_file_id`: each line has the `custom_id` and the reason in `error`.

## Stop, list, delete

With the `nadir` of the example above:

```python
nadir.batches.cancel("batch_…")       # The answers already written are kept
for job in nadir.batches.list():      # The most recent first
    print(job.id, job.status)
nadir.files.delete("file-…")          # Not a file of questions that a job uses
```

Nadir deletes the finished jobs and their files after 30 days.

## If it does not work

| What you see | What to do |
|---|---|
| It stays `validating` | Another job runs: Nadir does one at a time. If not, open Nadir again |
| `failed`: *Nadir stopped during this job* | The app was closed, updated, or the Mac was restarted. Keep the answers already written, and send the other lines again |
| `failed`: *Invalid JSONL at line …* | This line is not a complete JSON object. Each question must be on one line only. No question was asked |
| `failed`: *The input file must be in UTF-8* | Save the file again in UTF-8 |
| `model_not_found` in the errors | The name in `body.model` is not in the **Models** page, or this person may not use it |
| `503` in the errors | The model is stopped: start it, or let it start on demand |
| It is slow | People who chat go first, and a job uses half of the simultaneous requests at most. See the settings below |
| `413` when you send the file | More than 200 MB: cut it in several files |
| `409` when you delete a file | A job uses it. It goes with the job, after 30 days |

## Settings

The defaults are good for most people. To change one, write it in the file `.env` of the folder `~/Library/Application Support/Nadir`, for example `NADIR_BATCH_RETENTION_DAYS=7`, then restart Nadir.

| Name | Default | What it does |
|---|---|---|
| `NADIR_GATEWAY_BATCH_MAX_SHARE` | `0.5` | Part of the simultaneous requests that the jobs can use |
| `NADIR_GATEWAY_MAX_CONCURRENT_GLOBAL` | `8` | Simultaneous requests for all the models. Also in the **Settings** page |
| `NADIR_BATCH_LINE_TIMEOUT_SECONDS` | `600` | Longest time for one question |
| `NADIR_BATCH_FILE_MAX_MB` | `200` | Largest file |
| `NADIR_BATCH_RETENTION_DAYS` | `30` | Days before a finished job is deleted. `0`: never |
| `NADIR_GATEWAY_BATCH_POLL_SECONDS` | `15` | How often Nadir looks for a new job (3 at least) |
| `NADIR_GATEWAY_BATCH_WORKER_ENABLED` | `true` | `false`: Nadir does not run the jobs |

??? note "With an installation from source"
    The jobs run with `python manage.py serve` or `run_gateway`. If you turned off `NADIR_GATEWAY_BATCH_WORKER_ENABLED`, run them yourself with `python manage.py process_gateway_batches --max-jobs 1`. Add `--reconcile-stale` to close the jobs that ran when Nadir stopped.

Why it was made this way: [ADR 008](https://github.com/assiadialeb/nadir-mlx/blob/main/adr/008-files-batches-spike.md).
