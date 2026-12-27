# Quality benchmarks

Nadir supports four benchmark modes against **TEXT** or **MULTIMODAL** instances via the gateway (`:11380`):

| Mode | Description |
|------|-------------|
| **PERF** | Latency and throughput via vendored `llmbench.py` (default) |
| **QUALITY** | Industry tasks (`lm-eval`) + platform suites (`qualitybench`) |
| **COMPLETE** | Runs **PERF** then **QUALITY** sequentially on the same instance |
| **CONVERSATION** | Does the model read a long conversation again at each message? See [Long conversation](#long-conversation) |

!!! note "Privacy-first"
    The questions go to your model on this Mac, and the answers stay here. No cloud APIs. Only the questions of the industry tasks are downloaded, the first time. Platform fixtures live under `orchestrator/data/quality_suites/`.

## Prerequisites

Nothing to install: the Mac app and an installation from source contain everything.

The first **industry** test (IFEval, GSM8K) downloads about 20 MB: the questions from Hugging Face, and a language file of [NLTK](https://www.nltk.org/) from GitHub. The next ones work without the internet.

The Nadir runner passes `--apply_chat_template` to lm-eval (required for `local-chat-completions` against the gateway).

The industry tasks run with [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

!!! warning "Chat-completions API"
    Industry tasks use `local-chat-completions` against the Nadir gateway. Tasks that require **loglikelihood** scoring (e.g. MMLU) are excluded from `industry_lite` because the chat API does not support them.

## Launch from the UI

1. Open **Benchmarks** in Nadir.
2. Choose **Speed** (PERF), **Quality**, **Both** (COMPLETE) or **Conversation**.
3. For speed, choose **Quick**, **Standard** or **Full**. **Customize** changes the length of the answers, the requests at the same time and their number.
4. Choose a running text or vision model (gateway alias is resolved automatically), then **Run Test**.

The test sends the gateway API key by itself, and never gives it to another program. A speed test without any answered request is marked as failed, with the reason.

**Complete** creates a parent run plus two child runs (perf → quality). The parent page shows the results of both.

## Test a specialized model

The menu of the models also has the [specialized models](specialized-models.md), under the model that they use. The test sends their name, so their instructions and their reasoning apply:

| Test | Reasoning |
|------|-----------|
| **Speed** | Kept when the specialized model asks for it. Off for all the others, and for the model itself |
| **Quality** | That of the specialized model. When it reasons, each answer has up to 4,096 tokens |
| **Conversation** | That of the specialized model |

A speed test of a model that reasons waits for the end of its reasoning (up to 4,096 tokens). Then the answer stops at the same length as for the other models: 20, 100 or 400 tokens.

- **Answer starts** is the first word of the answer, not of the reasoning. The page also gives the length of the reasoning.
- **Typical time** is the reasoning and the answer: what you wait for. In **Compare**, it is the **whole answer**.
- **Tokens/s** count the reasoning: it is the speed of the engine, not the wait.
- The test takes longer: **Full** can need more than twice the time.

Version 0.8.5 took the start of the reasoning for the answer. For these results, the page shows no time, and asks to run the test again.

The temperature stays at 0 in every test, whatever the specialized model says: two results can then be compared.

The results have the name of the specialized model, in **History** and in **Compare**. To know what its settings change, test the model itself too, then compare the two: **Compare** suggests this pair.

## Compare two results

Choose a result for **A**. The menu of **B** then only has the results that share at least one test with it, those of the same kind first. The page shows the shared tests, and says in one sentence what only one of the two results has.

## Long conversation

An app sends the whole conversation again with each message. A server that keeps in memory what it has already read (prompt cache) reads only the new message. Another one reads everything again, and the wait grows with the conversation. With an assistant or an agent, this matters more than the writing speed.

The test has three parts:

| Part | What is sent |
|------|--------------|
| **Growing conversation** | A long text, then a short question, for each length |
| **Two conversations in turn** | A second conversation starts, then each one gets a short question |
| **Conversation with tools** | A request with three tools, a long result of a tool, then a short question |

| Length | Conversation up to | Time |
|--------|--------------------|------|
| **Quick** | 8,000 tokens | About 1 minute |
| **Full** | 32,000 tokens | 5 minutes or more |

When the limit of the server is shorter (**Memory for the conversation** in its settings), the test stops before it, and the page says it.

!!! note "Conversations near the limit"
    When a conversation passes three quarters of this limit, the vision engine (mlx-vlm) replaces its start by a summary, and reads everything again once. The test stays below this point. If your conversations are long, raise the limit or leave it empty.

The page starts with the answer: the model **reuses** the conversation, **reads everything again**, or reuses only **a part**. Then it shows, for each message, the tokens sent, the part already read, the time before the first word, and the writing speed.

- The part already read comes from the server (`cached_tokens`). When another program does not give it, the table shows a dash, and the answer comes from the waiting time. It is then less certain, and a small model can read too fast to tell: use **Full**.
- The model keeps its own settings, reasoning included. The speed test turns the reasoning off for most models, so do not compare their figures.
- The text of each test is new: what an older test left in memory does not help.
- Another request to the same model during the test can change the result.

This test is saved as a speed test: in **History**, the filter **Speed** shows both.

### Measured results

Full test on an Apple M5 Ultra, December 2026. The last column is the wait after a short question, at the end of 32,000 tokens.

| Model | Mode | Growing | In turn | With tools | Short question |
|-------|------|---------|---------|------------|----------------|
| Qwen3.8-Flash-Next, 4-bit, with MTP | Multimodal | Reused | Reused | Reused | 0.34 s |
| GLM-4.5-Air, 4-bit | Text | Reused | Reused | Reused | 0.56 s |
| Gemma 4 E2B, 4-bit | Multimodal | Reused | Reused | Reused | About 0.2 s |
| Gemma 4 E2B, 4-bit | Text | Reused | Reused | Reused | About 0.1 s |
| Gemma 4 E2B, 4-bit, **Remember the start of conversations** off | Multimodal | Read again | Read again | Read again | About 1.6 s |

Another model was at work during the tests of Gemma: its times are approximate.

The two large models show what is saved, and what still takes time:

| Model | Reading 24,000 new tokens | Writing after 2,000 tokens | Writing after 32,000 tokens |
|-------|---------------------------|----------------------------|-----------------------------|
| Qwen3.8-Flash-Next, 4-bit, with MTP | 11.2 s | 50 tokens/s | 45 tokens/s |
| GLM-4.5-Air, 4-bit | 21.6 s | 69 tokens/s | 37 tokens/s |

A long new text is read once, then the next questions start in about half a second. On this Mac, the full test of these two models took about 30 seconds: the times given above are for slower Macs.

## Preset `industry_lite`

| Task | Metric | Typical use |
|------|--------|-------------|
| `ifeval` | `prompt_level_strict_acc` | Instruction following |
| `gsm8k` | `exact_match` | Grade-school math, with the result written as asked (`#### 42`) |
| `gsm8k` | `result_match` | The same answers, on the result alone: shown as **GSM8K, result only** |

A large gap between the two GSM8K scores means that the model finds the result, but does not follow the form of the examples. lm-eval stops each GSM8K answer at 256 tokens: a model that writes a lot can be cut before its result.

**A model that thinks before it answers** gets up to 4096 tokens for each answer, reasoning included: with the usual limits, it would be stopped before its answer. The limits of the other models do not change. The test is longer, and the page of the result gives the limit used. When answers are still empty or cut, a message says how many: the scores are then lower than what the model can do.

Parameters: `temperature=0`, `num_concurrent=1`, `limit=100`, gateway chat-completions URL with `--apply_chat_template`.

The page of a result gives the settings that shape the answers: the temperature, the repetition penalty and the reasoning. **Compare** warns when they are different, or not known because a test is older than this information: a gap between the scores may then come from the settings, not from the model.

In an old installation without `lm_eval`, industry tasks are **skipped** with a clear reason; platform suites still run.

## Platform suites

| Suite | Cases | Scorers |
|-------|-------|---------|
| `text_platform` | 10 | `regex`, `contains`, `json_schema_valid`, `json_equals` |

Results appear as `text_platform_pass_rate` in quality metrics. JSON is accepted alone or in a Markdown code block.

!!! warning "VLM / OCR"
    Vision quality suites are **not** enabled while mlx-vlm HTTP serving has known thread-safety issues. Use PERF/multimodal chat benchmarks instead.

## Artifacts

| File | Content |
|------|---------|
| `logs/benchmarks/bench_<id>.json` | PERF llmbench output |
| `logs/benchmarks/bench_<id>_quality.json` | Normalized quality envelope |
| `logs/benchmarks/quality_<id>/` | Raw lm-eval output directory |

## CLI (lm-eval runner)

The wrapper mirrors llmbench invocation:

```bash
python -c "
from pathlib import Path
from orchestrator.vendor.lm_eval_runner import run_lm_eval
print(run_lm_eval('127.0.0.1', 11380, 'my-alias', Path('logs/benchmarks/manual_lm_eval')))
"
```

## Interpreting a complete run

Example summary on the parent run:

```text
Perf:     aggregate_tps 38 · TTFT p50 420 ms
Quality:  gsm8k_exact_match 74% · gsm8k_result_match 80% · ifeval_strict_acc 72% · text_platform_pass_rate 90%
```

In **Benchmarks > History**, choose what was tested: speed, quality, or both. With two finished tests or more, curves show how the results change.

## Compare with another program

To compare a model of Nadir with Ollama or another server, on this Mac:

1. Run a **Speed** test of your model, for example **Standard**.
2. Run the same test on the other program: choose it as the target, with its port (11434 for Ollama).
3. Open **Compare**: Nadir proposes the pairs that used the same test.

**Export JSON** saves the comparison in a file. Nothing is sent.

## Related docs

- [Instance lifecycle](instance-lifecycle.md) — ensure the instance stays RUNNING for long quality jobs
- [Nadir gateway](nadir-gateway.md) — alias routing used by all benchmark modes
