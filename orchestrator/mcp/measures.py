"""Benchmarks and memory, for an assistant that looks for the best options (MLX-166)."""

from __future__ import annotations

from typing import Any

from orchestrator.benchmark_results import PRESETS, preset_name
from orchestrator.conversation_benchmark import PRESETS as CONVERSATION_PRESETS
from orchestrator.conversation_benchmark import part_verdicts
from orchestrator.benchmark_selectors import build_benchmark_status_payload, comparison_rows, specialized_of
from orchestrator.benchmark_service import CONVERSATION_KIND, VALID_BENCHMARK_KINDS, conversation_params, start_benchmark
from orchestrator.mcp.options import option_values
from orchestrator.gpu_memory import gpu_limit_bytes
from orchestrator.memory_pressure import (
    estimate_instance_footprint_bytes,
    host_available_bytes,
    memory_reserve_bytes,
)
from orchestrator.models import BenchmarkRun, InferenceInstance
from orchestrator.prompt_cache import host_total_bytes

_IN_PROGRESS = ("PENDING", "RUNNING")
_MOST_RUNS = 50


def start_run(instance_id: int, kind: str, preset: str, specialized: str = "") -> dict[str, Any]:
    """Start a benchmark in the background.

    Raises:
        ValueError: unknown choice or name, model not running, or another benchmark in progress.
    """
    is_conversation = kind == CONVERSATION_KIND
    presets: dict[str, Any] = {item["id"]: item for item in (CONVERSATION_PRESETS if is_conversation else PRESETS)}
    if preset not in presets:
        raise ValueError(f"preset: must be one of: {', '.join(presets)}.")
    kinds = [*sorted(VALID_BENCHMARK_KINDS), CONVERSATION_KIND]
    if kind not in kinds:
        raise ValueError(f"kind: must be one of: {', '.join(kinds)}.")
    busy = BenchmarkRun.objects.filter(status__in=_IN_PROGRESS, parent_run__isnull=True).first()
    if busy:
        raise ValueError(f"Benchmark {busy.pk} is in progress. Two at once would give wrong results.")
    instance = InferenceInstance.objects.get(pk=instance_id)
    chosen = presets[preset]
    asked = conversation_params(preset) if is_conversation else {
        **{key: chosen[key] for key in ("categories", "concurrency", "num_requests")},
        "temperature": 0.0,
        "quality_preset": "industry_lite",
    }
    run = start_benchmark(
        target_type="INSTANCE",
        instance_id=instance_id,
        host=None,
        port=None,
        model_id="",
        # The options, to know later what was measured.
        params={**asked, "options": option_values(instance)},
        benchmark_kind="PERF" if is_conversation else kind,
        specialized=specialized,
    )
    return {**_run_row(run), "expected_duration": chosen["help"]}


def _run_row(run: BenchmarkRun) -> dict[str, Any]:
    return {
        "run_id": run.pk,
        "status": run.status,
        "kind": CONVERSATION_KIND if (run.params or {}).get("conversation") else run.benchmark_kind,
        "preset": preset_name(run.params),
        "instance_id": run.instance_id,
        "model_name": run.instance.model_name if run.instance else run.model_id,
        "specialized_model": specialized_of(run).get("name"),
        "created_at": run.created_at.isoformat(),
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
    }


def list_runs(instance_id: int | None) -> list[dict[str, Any]]:
    """The most recent benchmarks, without their results."""
    runs = BenchmarkRun.objects.filter(parent_run__isnull=True).select_related("instance")
    if instance_id is not None:
        runs = runs.filter(instance_id=instance_id)
    return [_run_row(run) for run in runs[:_MOST_RUNS]]


def _get_run(run_id: int) -> BenchmarkRun:
    run = BenchmarkRun.objects.select_related("instance").filter(pk=run_id).first()
    if run is None:
        raise ValueError(f"Benchmark {run_id} not found.")
    return run


def get_run(run_id: int) -> dict[str, Any]:
    """Progress of a benchmark, and its results when they are ready."""
    run = _get_run(run_id)
    children = {child.benchmark_kind: child for child in run.child_runs.all()}
    payload = build_benchmark_status_payload(run, children.get("PERF"), children.get("QUALITY"))
    return {
        **_run_row(run),
        "error": payload["error_message"],
        "warnings": payload["warnings"],
        "phase": payload["phase"],
        "speed": payload["perf_summaries"],
        "conversation": _conversation(run),
        "quality": payload["quality_metrics"],
        "options": (run.params or {}).get("options"),
    }


def _conversation(run: BenchmarkRun) -> dict[str, Any] | None:
    """What each message cost, and whether the model read the conversation again."""
    measured = (run.results or {}).get("conversation")
    return measured and {"verdicts": part_verdicts(measured), "messages": measured["messages"]}


def compare_runs(first_id: int, second_id: int) -> dict[str, Any]:
    """Two finished benchmarks side by side, with the options that differ."""
    runs = [_get_run(first_id), _get_run(second_id)]
    for run in runs:
        if run.status != "COMPLETED":
            raise ValueError(f"Benchmark {run.pk} has no result: {run.status.lower()}.")
    first, second = ((run.params or {}).get("options") for run in runs)
    different = None
    if first is not None and second is not None:
        different = {
            name: {"first": first.get(name), "second": second.get(name)}
            for name in sorted({*first, *second})
            if first.get(name) != second.get(name)
        }
    return {
        "first": _run_row(runs[0]),
        "second": _run_row(runs[1]),
        "speed": [
            {"scenario": row["scenario"], "first": row["left"], "second": row["right"]}
            for row in comparison_rows(*runs)
        ],
        "conversation": {"first": _conversation(runs[0]), "second": _conversation(runs[1])},
        "quality": {"first": runs[0].quality_metrics, "second": runs[1].quality_metrics},
        # Unknown for benchmarks started from the app.
        "different_options": different,
    }


def _gigabytes(size: int | None) -> float | None:
    return None if size is None else round(size / 1024**3, 1)


def memory_state() -> dict[str, Any]:
    """Memory of the Mac, and what each model needs."""
    total, reserve = host_total_bytes(), memory_reserve_bytes()
    available = host_available_bytes()  # The reserve is already taken off.
    used = total - reserve - available if total is not None and available is not None else None
    return {
        "unit": "GB",
        "total": _gigabytes(total),
        "in_use": _gigabytes(used),
        "to_keep_free": _gigabytes(reserve),
        "available_for_models": _gigabytes(available),
        "limit_for_all_models": _gigabytes(gpu_limit_bytes()),
        "models": [
            {
                "instance_id": instance.pk,
                "model_name": instance.model_name,
                "status": instance.status,
                "estimated_need": _gigabytes(estimate_instance_footprint_bytes(
                    instance.model_name, instance.server_config, launch_mode=instance.launch_mode
                )),
            }
            for instance in InferenceInstance.objects.order_by("model_name", "port")
        ],
    }
