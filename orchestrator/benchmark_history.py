"""What the History and Compare pages of the benchmarks show (MLX-159)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from django.conf import settings
from django.db.models import QuerySet
from django.http import Http404
from django.utils import timezone
from django.utils.formats import date_format

from orchestrator import benchmark_results as results
from orchestrator import benchmark_selectors as selectors
from orchestrator.conversation_results import compared_messages, messages_by_name
from orchestrator.model_rows import kind_choices
from orchestrator.models import BenchmarkRun, InferenceInstance
from orchestrator.quality_settings import comparison_warning

_TARGETS = (("INSTANCE", "Nadir-MLX"), ("ENDPOINT", "Another program"))
_TESTED_KINDS = ("TEXT", "MULTIMODAL")
# Filters that are folded away until one is used.
_MORE_FILTERS = ("instance_id", "launch_mode", "target_type", "preset_key")
_TRENDS = (
    ("ttft_p50_ms", "Answer starts after", "lower is better", results.duration),
    ("aggregate_tps", "Total speed, tokens/s", "higher is better", results.rate),
    ("latency_p50_ms", "Typical time", "lower is better", results.duration),
    ("latency_p95_ms", "Slowest 5%", "lower is better", results.duration),
)
_MAX_CHOICES = 100


def _top_runs() -> QuerySet[BenchmarkRun]:
    """Runs asked by the user, without the two halves of a speed and quality test."""
    return BenchmarkRun.objects.filter(parent_run__isnull=True).select_related("instance")


# History


def history_context(params: Mapping[str, Any]) -> dict[str, Any]:
    filters = selectors.parse_benchmark_history_query(params)
    if not params.get("scenario"):
        filters["scenario"] = results.COMMON_SCENARIO
    runs, page_obj = selectors.paginate_benchmark_runs(selectors.filter_benchmark_runs(filters), filters["page"])
    every_run = list(_top_runs())
    return {
        "filters": filters,
        "is_filtered": any(filters[key] for key in ("model_name", "benchmark_kind", "status", *_MORE_FILTERS)),
        "more_is_open": any(filters[key] for key in _MORE_FILTERS),
        "rows": [results.run_row(run, filters["scenario"]) for run in runs],
        "page_obj": page_obj,
        "choices": _choices(every_run, filters),
        "history_query": selectors.build_benchmark_history_query(**{**filters, "page": None}),
        **_trends(filters),
    }


def _choices(runs: list[BenchmarkRun], filters: dict[str, Any]) -> dict[str, list[tuple[Any, str]]]:
    names = {results.model_name(run) for run in runs} | {filters["model_name"]}
    presets = {
        selectors.benchmark_preset_key(run.params): _preset_label(run)
        for run in runs if run.benchmark_kind != "QUALITY"
    }
    scenarios = {item.get("scenario") for run in runs for item in selectors.resolve_perf_summaries(run)}
    scenarios |= {filters["scenario"]}
    return {
        "models": [(name, name) for name in sorted(names - {""}, key=str.lower)],
        "tests": list(results.KIND_LABELS.items()),
        "statuses": list(results.STATUS_LABELS.items()),
        "servers": [
            (server.pk, f"{server.model_name} (port {server.port})")
            for server in InferenceInstance.objects.order_by("model_name", "port")
        ],
        "kinds": [(mode, kind) for mode, kind in kind_choices() if mode in _TESTED_KINDS],
        "targets": list(_TARGETS),
        "presets": sorted(presets.items(), key=lambda item: item[1]),
        "scenarios": [(name, results.scenario_label(name)) for name in sorted(scenarios - {None})],
    }


def _preset_label(run: BenchmarkRun) -> str:
    name = results.preset_name(run.params)
    if (run.params or {}).get("conversation"):
        return f"Conversation: {name}"
    return name if name != "Custom" else f"Custom: {results.settings_text(run)}"


def _trends(filters: dict[str, Any]) -> dict[str, Any]:
    """Four small charts of one model. A line across several models would mean nothing."""
    scenario, asked = filters["scenario"], filters["model_name"].lower()
    runs = [
        run for run in selectors.runs_for_chart_filters(filters)
        if (selectors.summary_for_scenario(run, scenario) or {}).get("scenario") == scenario
    ]
    # The filter also finds longer names: keep the exact one when it exists.
    runs = [run for run in runs if results.model_name(run).lower() == asked] or runs
    # Another program is another story, told alone when Nadir-MLX did not run this model.
    runs = [run for run in runs if run.target_type == "INSTANCE"] or runs
    if len({results.model_name(run) for run in runs}) > 1:
        return {"trends": [], "choose_a_model": True}
    series = selectors.chart_series_for_runs(runs, scenario=scenario)
    trends = []
    for key, title, better, show in _TRENDS:
        values = series["datasets"][key]
        known = [value for value in values if value is not None]
        if len(known) > 1:
            trends.append({
                "id": key, "title": title, "better": better, "first": show(known[0]), "last": show(known[-1]),
                "values": values,
            })
    return {"trends": trends, "chart": {"labels": series["labels"], "series": {t["id"]: t["values"] for t in trends}}}


# Compare


def compare_context(params: Mapping[str, Any]) -> dict[str, Any]:
    completed = _top_runs().filter(status="COMPLETED").prefetch_related("child_runs").order_by("-completed_at")
    chosen = [_chosen(params.get(key)) for key in ("run_a", "run_b")]
    offered = {run.pk: run for run in [*chosen, *completed[:_MAX_CHOICES]] if run and not results.failure_reason(run)}
    newest_first = sorted(offered.values(), key=_moment, reverse=True)
    context: dict[str, Any] = {
        "run_a": chosen[0],
        "run_b": chosen[1],
        "options": [(run.pk, _run_label(run)) for run in newest_first],
        "options_b": [(run.pk, _run_label(run)) for run in newest_first],
        "pairs": _suggested_pairs(completed.exclude(benchmark_kind="QUALITY"), params),
    }
    run_a, run_b = chosen
    if run_a:
        similar = [run for run in newest_first if run != run_a and _shares_a_test(run_a, run)]
        context["similar"] = similar[0].pk if similar else None
        if run_b and run_b not in similar:  # An older link: the menu still says what is shown.
            similar.append(run_b)
        same_kind_first = sorted(similar, key=lambda run: results.kind_label(run) != results.kind_label(run_a))
        context["options_b"] = [(run.pk, _run_label(run)) for run in same_kind_first]
    if run_a and run_b:
        speed_rows = _speed_rows(run_a, run_b)
        context |= {
            "only": _only_in_one(run_a, run_b),
            "speed_rows": speed_rows,
            "starts_rows": [row for row in speed_rows if row["a"]["starts_value"] and row["b"]["starts_value"]],
            "speed_warning": results.speed_warning(*chosen),
            "quality_rows": _quality_rows(*chosen),
            "quality_warning": _quality_warning(*chosen),
            "message_rows": compared_messages(*(run.results for run in chosen)),
        }
    return context


def _tests(run: BenchmarkRun) -> dict[str, list[str]]:
    """The tests that have a figure in this result, by part of the page."""
    return {
        "speed": [
            results.scenario_label(row.get("scenario")) for row in selectors.resolve_perf_summaries(run) if "error" not in row
        ],
        "quality": [row["label"] for row in results.quality_rows(_quality_metrics(run))],
        "conversation": list(messages_by_name(run.results)),
    }


def _shares_a_test(run_a: BenchmarkRun, run_b: BenchmarkRun) -> bool:
    ours, theirs = _tests(run_a), _tests(run_b)
    return any(set(ours[part]) & set(theirs[part]) for part in ours)


def _only_in_one(run_a: BenchmarkRun, run_b: BenchmarkRun) -> list[str]:
    """What the page leaves out: ``Only in A: conversation.``"""
    tests = {"A": _tests(run_a), "B": _tests(run_b)}
    found = []
    for side, other in (("A", "B"), ("B", "A")):
        parts = []
        for part, names in tests[side].items():
            alone = [name for name in names if name not in tests[other][part]]
            if alone:
                # A whole part has a name. Else, each test is named.
                parts.append(part if len(alone) == len(names) else f"{part} ({'; '.join(alone)})")
        if parts:
            found.append(f"Only in {side}: {', '.join(parts)}.")
    return found


def _chosen(raw: object) -> BenchmarkRun | None:
    value = str(raw or "").strip()
    if not value.isdigit():
        return None
    run = BenchmarkRun.objects.filter(pk=int(value), status="COMPLETED").select_related("instance", "parent_run").first()
    if run is None:
        raise Http404
    # Older links name the speed half of a speed and quality test.
    return run.parent_run if run.parent_run and run.parent_run.status == "COMPLETED" else run


def _moment(run: BenchmarkRun) -> Any:
    return run.completed_at or run.created_at


def _run_label(run: BenchmarkRun) -> str:
    when = date_format(timezone.localtime(_moment(run)), "j M, H:i")
    where = "" if run.target_type == "INSTANCE" else f" · {_place(run)}"
    return f"{results.model_name(run)}{where} · {results.kind_label(run)} · {when}"


def _place(run: BenchmarkRun, *, in_full: bool = False) -> str:
    """Where the model ran, in a few words."""
    address = urlsplit(run.endpoint_url).netloc or run.endpoint_url
    if selectors.benchmark_endpoint_kind(run, settings.NADIR_GATEWAY_PORT) == "external":
        return address
    return f"Nadir-MLX ({address})" if in_full else "Nadir-MLX"


def _suggested_pairs(completed: QuerySet[BenchmarkRun], params: Mapping[str, Any]) -> list[dict[str, Any]]:
    preset = str(params.get("preset") or "").strip() or None
    pairs: dict[str, dict[str, Any]] = {}
    for pair in selectors.find_comparison_candidates(completed, preset_key=preset):
        # Nadir-MLX first: the same two places make one suggestion.
        run_a, run_b = sorted(pair, key=lambda run: (run.target_type != "INSTANCE", run.endpoint_url))
        same = _place(run_a) == _place(run_b)
        places = f"{_place(run_a, in_full=same)} and {_place(run_b, in_full=same)}"
        # The newest pair of each sort comes first, and is enough.
        pairs.setdefault(f"{results.model_name(run_a)}: {places}", {"a": run_a.pk, "b": run_b.pk})
    for run_a, run_b in selectors.find_draft_ab_pairs(completed, preset_key=preset):
        drafts = f"{_draft(run_a)} and {_draft(run_b)}"
        pairs.setdefault(f"{results.model_name(run_a)}: {drafts}", {"a": run_a.pk, "b": run_b.pk})
    for model, special in selectors.find_specialized_pairs(completed, preset_key=preset):
        label = f"{results.model_name(model)} and {results.model_name(special)}: {results.kind_label(model).lower()}"
        pairs.setdefault(label, {"a": model.pk, "b": special.pk})
    return [{"label": label, **pair} for label, pair in pairs.items()]


def _draft(run: BenchmarkRun) -> str:
    label = selectors.benchmark_draft_label(run.params)
    return "without fast drafting" if label == "No draft" else f"with fast drafting ({label})"


def _side_by_side(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One line for each label found on both sides, in the order of the tests."""
    others = {row["label"]: row for row in right}
    return [{"label": row["label"], "a": row, "b": others[row["label"]]} for row in left if row["label"] in others]


def _speed_rows(run_a: BenchmarkRun, run_b: BenchmarkRun) -> list[dict[str, Any]]:
    left, right = (
        [row for row in selectors.resolve_perf_summaries(run) if "error" not in row] for run in (run_a, run_b)
    )
    shared = {row.get("scenario") for row in left} & {row.get("scenario") for row in right}
    left, right = ([row for row in side if row.get("scenario") in shared] for side in (left, right))
    # Built together: the bars of both sides have the same scale.
    rows = results.speed_rows([*left, *right])
    return _side_by_side(rows[:len(left)], rows[len(left):])


def _quality_rows(*runs: BenchmarkRun) -> list[dict[str, Any]]:
    return _side_by_side(*(results.quality_rows(_quality_metrics(run)) for run in runs))


def _quality_half(run: BenchmarkRun) -> BenchmarkRun | None:
    return next((half for half in run.child_runs.all() if half.benchmark_kind == "QUALITY"), None)


def _quality_metrics(run: BenchmarkRun) -> dict[str, Any]:
    return selectors.resolve_quality_metrics(run, _quality_half(run))


def _quality_warning(*runs: BenchmarkRun) -> str:
    if not all(map(_quality_metrics, runs)):
        return ""
    return comparison_warning(*map(_quality_settings, runs))


def _quality_settings(run: BenchmarkRun) -> dict[str, Any] | None:
    return (selectors.resolve_quality_results(run, _quality_half(run)) or {}).get("settings")
