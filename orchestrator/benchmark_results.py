"""What the Benchmarks pages show: presets, and results in plain words (MLX-159)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from orchestrator.benchmark_selectors import (
    benchmark_run_list_row,
    ignored_reasoning,
    keeps_reasoning,
    quality_metric_label,
    resolve_perf_summaries,
    specialized_of,
    tested_name,
)
from orchestrator.conversation_benchmark import GROWING, part_verdicts
from orchestrator.conversation_benchmark import PRESETS as CONVERSATION_PRESETS
from orchestrator.models import BenchmarkRun
from orchestrator.quality_settings import settings_text as settings_text_of_test

# The first one is not the default: see DEFAULT_PRESET.
PRESETS = (
    {"id": "quick", "name": "Quick", "help": "One question at a time. About 1 minute.",
     "categories": ["medium"], "concurrency": [1], "num_requests": 5},
    {"id": "standard", "name": "Standard", "help": "One, then four at once. About 5 minutes.",
     "categories": ["medium"], "concurrency": [1, 4], "num_requests": 20},
    {"id": "full", "name": "Full", "help": "All lengths, up to eight at once. Over 20 minutes.",
     "categories": ["short", "medium", "long"], "concurrency": [1, 2, 4, 8], "num_requests": 20},
)
DEFAULT_PRESET = PRESETS[1]
KIND_LABELS = {"PERF": "Speed", "QUALITY": "Quality", "COMPLETE": "Speed and quality"}
STATUS_LABELS = {"PENDING": "Waiting", "RUNNING": "Running", "COMPLETED": "Completed", "FAILED": "Failed"}
STATUS_DOTS = {"PENDING": "dot--busy", "RUNNING": "dot--busy", "COMPLETED": "dot--ready", "FAILED": "dot--failed"}
_CONVERSATION_SCORES = {"reused": "Reused", "partly": "Partly reused", "again": "Read again"}
_NUMBERS = {2: "two", 3: "three", 4: "four", 8: "eight"}
# Every preset includes this one, so models can be compared with it.
COMMON_SCENARIO = "medium_conc1"


def no_answer_reason(results: dict[str, Any] | None) -> str:
    """Why a speed test measured nothing; empty when at least one request was answered."""
    entries = (results or {}).get("results") or []
    if not entries or any("error" not in (entry.get("summary") or {}) for entry in entries):
        return ""
    errors = [request.get("error") for entry in entries for request in entry.get("requests") or []]
    first = next((str(error) for error in errors if error), "The server gave no reason.")
    if "401" in first:
        return "No request was answered: the key was refused (401)."
    return f"No request was answered. {first.splitlines()[0]}"


def model_name(run: BenchmarkRun) -> str:
    """The tested name, or that of its model, or the name asked to another program."""
    return tested_name(run) or "Another program"


def kind_label(run: BenchmarkRun) -> str:
    """What was tested. A long conversation is kept as a speed test."""
    return "Conversation" if (run.params or {}).get("conversation") else KIND_LABELS[run.benchmark_kind]


def failure_reason(run: BenchmarkRun) -> str:
    """The message of a failed run. Older versions saved a run without any answer as completed."""
    if run.status == "FAILED":
        return run.error_message or "The test stopped without a reason."
    return no_answer_reason(run.results) if run.benchmark_kind == "PERF" else ""


def scenario_label(scenario: object) -> str:
    """``medium_conc4`` in plain words."""
    length, _, level = str(scenario or "").partition("_conc")
    if not level.isdigit():
        return str(scenario or "Test")
    count = int(level)
    return f"{length.capitalize()}, {'one at a time' if count == 1 else f'{_NUMBERS.get(count, count)} at once'}"


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def duration(value: object) -> str:
    number = _number(value)
    if number is None:
        return "—"
    return f"{number:.0f} ms" if number < 1000 else f"{number / 1000:.1f} s"


def rate(value: object) -> str:
    number = _number(value)
    return "—" if number is None else f"{number:.1f}"


def _tokens(value: object) -> str:
    number = _number(value)
    return "—" if number is None else f"{number:,.0f} tokens"


def _success(summary: dict[str, Any]) -> str:
    done, _, asked = str(summary.get("success_rate") or "").partition("/")
    if not (done.isdigit() and asked.isdigit() and int(asked)):
        return "—"
    return "100%" if done == asked else f"{done} of {asked}"


def with_widths(rows: list[dict[str, Any]], value: str, width: str) -> None:
    """Length of each bar, as a percentage of the longest."""
    longest = max((row[value] or 0 for row in rows), default=0)
    for row in rows:
        row[width] = round(100 * (row[value] or 0) / longest) if longest else 0


def speed_rows(summaries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [
        {
            "label": scenario_label(summary.get("scenario")),
            "concurrency": summary.get("concurrency"),
            "failed": "error" in summary,
            "success": "None" if "error" in summary else _success(summary),
            "starts": duration(summary.get("ttft_p50_ms")),
            "typical": duration(summary.get("latency_p50_ms")),
            "slowest": duration(summary.get("latency_p95_ms")),
            "speed": rate(summary.get("tps_per_req_median")),
            "total": rate(summary.get("aggregate_tps")),
            "reasoning": _tokens(summary.get("reasoning_tokens_median")),
            "starts_value": _number(summary.get("ttft_p50_ms")),
            "total_value": _number(summary.get("aggregate_tps")),
        }
        for summary in summaries
    ]
    with_widths(rows, "starts_value", "starts_width")
    with_widths(rows, "total_value", "total_width")
    return rows


def speed_note(run: BenchmarkRun, summaries: list[dict[str, Any]]) -> str:
    """What to know about the figures of a model that reasons; empty for the others."""
    if not summaries or not keeps_reasoning(run):
        return ""
    if any(ignored_reasoning(run, summary) for summary in summaries):
        return (
            "This older test did not wait for the end of the reasoning: when the answer starts is not known. "
            "Run it again to see it. The tokens/s are right."
        )
    return (
        "This model reasons before it answers. The times include the reasoning, then an answer as long as that of "
        "the other models. The tokens/s count the reasoning."
    )


def speed_warning(run_a: BenchmarkRun, run_b: BenchmarkRun) -> str:
    """Why the speeds of two tests differ when a model reasons. Empty when both are measured in the same way."""
    runs = {"A": run_a, "B": run_b}
    older = [
        side for side, run in runs.items()
        if any(ignored_reasoning(run, summary) for summary in resolve_perf_summaries(run))
    ]
    if older:
        return (
            f"{' and '.join(older)}: this older test did not wait for the end of the reasoning. "
            "Run it again to compare the times. The tokens/s are right."
        )
    reasoning = [side for side, run in runs.items() if keeps_reasoning(run)]
    if len(reasoning) != 1:
        return ""
    return (
        f"Only {reasoning[0]} reasons before it answers. Its times include the reasoning, then an answer of the "
        "same length. Its tokens/s count the reasoning."
    )


def speed_tiles(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The four figures at the top of a result."""
    answered = [row for row in rows if not row["failed"]]
    if not answered:
        return []
    alone = answered[0]
    best = max(answered, key=lambda row: row["total_value"] or 0)
    complete = all(row["success"] == "100%" for row in rows)
    return [
        {"title": "Answer starts after", "value": alone["starts"], "help": alone["label"]},
        {"title": "Writing speed", "value": f"{alone['speed']} tokens/s", "help": "For one request"},
        {"title": "Best total speed", "value": f"{best['total']} tokens/s", "help": best["label"]},
        {"title": "Success", "value": "100%" if complete else "Partial",
         "help": "Every request was answered" if complete else "Some requests failed, see below"},
    ]


def quality_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    values = ((quality_metric_label(key), _number(value)) for key, value in metrics.items())
    return [
        {"label": "Nadir-MLX tests" if label == "Platform" else label, "value": f"{value:g}%",
         "width": round(min(max(value, 0), 100))}
        for label, value in values if value is not None
    ]


def preset_name(params: dict[str, Any] | None) -> str:
    """Name of the preset with these settings, or ``Custom``."""
    asked = params or {}
    for preset in CONVERSATION_PRESETS:
        if asked.get("conversation") == preset["id"]:
            return preset["name"]
    for preset in PRESETS:
        if all(asked.get(key) == preset[key] for key in ("categories", "concurrency", "num_requests")):
            return str(preset["name"])
    return "Custom"


def _summary(run: BenchmarkRun, scenario: str) -> dict[str, Any]:
    """The results of this scenario, or the first ones of a run that did not test it."""
    summaries = resolve_perf_summaries(run)
    same = (item for item in summaries if item.get("scenario") == scenario)
    return next(same, summaries[0] if summaries else {})


def run_row(run: BenchmarkRun, scenario: str = COMMON_SCENARIO) -> dict[str, Any]:
    """One line of the last results and of the history."""
    row = benchmark_run_list_row(run, scenario)
    summary = _summary(run, scenario)
    scores = [f"{score['label']} {score['value']}" for score in quality_rows(run.quality_metrics)]
    conversation = (run.results or {}).get("conversation")
    if conversation:
        scores = [_CONVERSATION_SCORES.get(part_verdicts(conversation).get(GROWING, ""), "")]
    status = "FAILED" if failure_reason(run) else run.status
    return row | {
        "kind": kind_label(run),
        "preset": "" if run.benchmark_kind == "QUALITY" else preset_name(run.params),
        "status_label": STATUS_LABELS[status],
        "status_dot": STATUS_DOTS[status],
        "score": scores[0] if scores else "",
        "is_running": run.status in ("PENDING", "RUNNING"),
        "starts": duration(summary.get("ttft_p50_ms")),
        "speed": rate(summary.get("tps_per_req_median")),
    }


def speed_by_model(runs: Iterable[BenchmarkRun]) -> list[dict[str, Any]]:
    """The last measured writing speed of each model, the fastest first; ``runs`` start with the newest."""
    speeds: dict[str, float] = {}
    for run in runs:
        name = model_name(run)
        summary = _summary(run, COMMON_SCENARIO)
        speed = _number(summary.get("tps_per_req_median"))
        if speed and summary.get("scenario") == COMMON_SCENARIO:
            speeds.setdefault(name, speed)
    rows = [{"label": name, "speed": speed, "value": rate(speed)} for name, speed in speeds.items()]
    rows.sort(key=lambda row: -row["speed"])
    with_widths(rows, "speed", "width")
    return rows


def _step(number: int, name: str, child: BenchmarkRun | None) -> dict[str, Any]:
    status = child.status if child else "PENDING"
    return {"name": f"{number} of 2: {name}", "label": STATUS_LABELS[status], "dot": STATUS_DOTS[status]}


def settings_text(run: BenchmarkRun) -> str:
    params = run.params or {}
    if run.benchmark_kind == "QUALITY":
        return str(params.get("quality_preset", "industry_lite"))
    if params.get("conversation"):
        return f"{preset_name(params)}; the model keeps its own settings, reasoning included"
    levels = ", ".join(str(level) for level in params.get("concurrency") or [])
    lengths = ", ".join(str(category) for category in params.get("categories") or [])
    reasoning = "; with reasoning" if keeps_reasoning(run) else ""
    return f"{lengths}; {levels} at the same time; {params.get('num_requests', '?')} requests for each test{reasoning}"


def result_page(payload: dict[str, Any], run: BenchmarkRun, children: list[BenchmarkRun]) -> dict[str, Any]:
    """What the page of one result shows, from the payload also used while the test runs."""
    by_kind = {child.benchmark_kind: child for child in children}
    reason = failure_reason(run)
    status = "FAILED" if reason else run.status
    rows = speed_rows(payload["perf_summaries"])
    skipped = payload["industry_skipped_reason"]
    steps = []
    if run.benchmark_kind == "COMPLETE":
        steps = [_step(1, "speed", by_kind.get("PERF")), _step(2, "quality", by_kind.get("QUALITY"))]
    return {
        "name": model_name(run),
        "specialized_from": run.instance.model_name if run.instance and specialized_of(run) else "",
        "kind": kind_label(run),
        "status_label": STATUS_LABELS[status],
        "status_dot": STATUS_DOTS[status],
        "is_finished": run.status in ("COMPLETED", "FAILED"),
        "failure": reason,
        "speed_rows": rows,
        "speed_note": speed_note(run, payload["perf_summaries"]),
        "tiles": speed_tiles(rows),
        "quality_rows": quality_rows(payload["quality_metrics"]),
        "quality_cases": [
            {"name": str(case.get("id", "")).replace("_", " ").capitalize(), "passed": case.get("passed")}
            for case in payload["platform_suite"].get("cases") or []
        ],
        "warnings": [*payload["warnings"], *([skipped] if skipped and skipped not in payload["warnings"] else [])],
        "steps": steps,
        "settings": settings_text(run),
        "quality_max_tokens": payload["quality_max_tokens"],
        "quality_settings": settings_text_of_test(payload["quality_settings"]) if payload["quality_metrics"] else "",
        "compare_id": run.id,
    }
