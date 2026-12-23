# Quality benchmarks

Nadir supports three benchmark modes against **TEXT** or **MULTIMODAL** instances via the gateway (`:11380`):

| Mode | Description |
|------|-------------|
| **PERF** | Latency and throughput via vendored `llmbench.py` (default) |
| **QUALITY** | Industry tasks (`lm-eval`) + platform suites (`qualitybench`) |
| **COMPLETE** | Runs **PERF** then **QUALITY** sequentially on the same instance |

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

1. Open **Benchmarks** in the Nadir dashboard.
2. Choose **Speed** (PERF), **Quality**, or **Both** (COMPLETE).
3. For speed, choose **Quick**, **Standard** or **Full**. **Customize** changes the length of the answers, the requests at the same time and their number.
4. Choose a running text or vision model (gateway alias is resolved automatically), then **Run Test**.

The test sends the gateway API key by itself, and never gives it to another program. A speed test without any answered request is marked as failed, with the reason.

**Complete** creates a parent run plus two child runs (perf → quality). The parent page shows the results of both.

## Preset `industry_lite`

| Task | Metric | Typical use |
|------|--------|-------------|
| `ifeval` | `prompt_level_strict_acc` | Instruction following |
| `gsm8k` | `exact_match` | Grade-school math, with the result written as asked (`#### 42`) |
| `gsm8k` | `result_match` | The same answers, on the result alone: shown as **GSM8K, result only** |

A large gap between the two GSM8K scores means that the model finds the result, but does not follow the form of the examples. lm-eval stops each GSM8K answer at 256 tokens: a model that writes a lot can be cut before its result.

**A model that thinks before it answers** gets up to 4096 tokens for each answer, reasoning included: with the usual limits, it would be stopped before its answer. The limits of the other models do not change. The test is longer, and the page of the result gives the limit used. When answers are still empty or cut, a message says how many: the scores are then lower than what the model can do.

Parameters: `temperature=0`, `num_concurrent=1`, `limit=100`, gateway chat-completions URL with `--apply_chat_template`.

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

In **Benchmarks > History**, choose what was tested: speed, quality, or both.

## Related docs

- [Instance lifecycle](instance-lifecycle.md) — ensure the instance stays RUNNING for long quality jobs
- [Nadir gateway](nadir-gateway.md) — alias routing used by all benchmark modes
