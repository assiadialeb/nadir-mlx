"""Run HTTP benchmarks against MLX or OpenAI-compatible endpoints via llmbench.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import httpx
from django.conf import settings
from django.db.models import Q
from django.utils import timezone

from .benchmark_results import no_answer_reason
from .benchmark_selectors import draft_profile_from_server_config, keeps_reasoning
from .conversation_benchmark import LENGTHS, ask_server, measure_conversation
from .gateway_aliases import instance_gateway_alias
from .gateway_client_auth import UNCOUNTED, gateway_api_key, gateway_auth_headers
from .models import BenchmarkRun, InferenceInstance
from .quality_benchmark_service import execute_quality_benchmark
from .secret_store import GATEWAY_KEY_NAME
from .security_utils import (
    benchmark_endpoint_enabled,
    build_validated_http_url,
    public_error_message,
    validated_benchmark_artifact_path,
    validated_gateway_chat_completions_url,
    validated_launch_port,
    validated_subprocess_model_reference,
    validate_benchmark_endpoint_host,
    validate_outbound_http_host,
)
from .skills import context_tokens
from .specialized_models import SpecializedModel, find_specialized
from .translation import SOURCE_OPTION, TARGET_OPTION, translation_of

LLMBENCH_SCRIPT = Path(__file__).resolve().parent / "vendor" / "llmbench.py"
BENCHMARK_TIMEOUT_SECONDS = 3600
BENCHMARK_MAX_REQUESTS_PER_SCENARIO = 500
VALID_BENCHMARK_KINDS = frozenset({"PERF", "QUALITY", "COMPLETE"})
# Kept as a speed test, with the length of the conversation in its settings.
CONVERSATION_KIND = "CONVERSATION"
_RUNNER_PID_PARAM = "runner_pid"


def _benchmark_output_path(run_id: int) -> Path:
    return validated_benchmark_artifact_path(run_id, f"bench_{run_id}.json")


def _quality_artifact_path(run_id: int) -> Path:
    return validated_benchmark_artifact_path(run_id, f"bench_{run_id}_quality.json")


def _quality_output_dir(run_id: int) -> Path:
    return validated_benchmark_artifact_path(run_id, f"quality_{run_id}")


def _remove_benchmark_artifacts(run: BenchmarkRun) -> None:
    _benchmark_output_path(run.id).unlink(missing_ok=True)
    _quality_artifact_path(run.id).unlink(missing_ok=True)
    quality_dir = _quality_output_dir(run.id)
    if quality_dir.is_dir():
        for path in quality_dir.rglob("*"):
            if path.is_file():
                path.unlink()
        for path in sorted(quality_dir.rglob("*"), reverse=True):
            if path.is_dir():
                path.rmdir()
        quality_dir.rmdir()


def delete_benchmark_run(run_id: int) -> None:
    """Delete a single benchmark run and its JSON artifact."""
    run = BenchmarkRun.objects.filter(id=run_id).first()
    if not run:
        raise ValueError("Benchmark run not found.")
    if run.status in ("PENDING", "RUNNING"):
        raise ValueError("Cannot delete a benchmark while it is running.")
    for child in run.child_runs.all():
        _remove_benchmark_artifacts(child)
        child.delete()
    _remove_benchmark_artifacts(run)
    run.delete()


def delete_benchmark_runs_for_model(folder_name: str) -> int:
    """Delete benchmark DB rows and JSON artifacts linked to a model folder."""
    runs = BenchmarkRun.objects.filter(
        Q(instance__model_name=folder_name) | Q(model_id=folder_name),
        parent_run__isnull=True,
    )
    run_ids = list(runs.values_list("id", flat=True))
    for run_id in run_ids:
        delete_benchmark_run(run_id)
    return len(run_ids)


def _build_command(run: BenchmarkRun, output_path: Path) -> list[str]:
    params = run.params or {}
    raw_host = str(params["host"])
    if run.target_type == "ENDPOINT":
        safe_host = validate_benchmark_endpoint_host(raw_host)
    else:
        safe_host = validate_outbound_http_host(raw_host)
    safe_port = validated_launch_port(int(params["port"]))
    cmd = [
        sys.executable,
        str(LLMBENCH_SCRIPT),
        "--host",
        safe_host,
        "--port",
        str(safe_port),
        "--num-requests",
        str(params.get("num_requests", 5)),
        "--temperature",
        str(params.get("temperature", 0.0)),
        "--output",
        str(output_path),
    ]

    # One option with every value: when repeated, only the last one counts.
    cmd.extend(["--concurrency", *(str(level) for level in params.get("concurrency", [1, 4]))])
    cmd.extend(["--categories", *params.get("categories", ["medium"])])

    if keeps_reasoning(run):
        cmd.append("--keep-reasoning")

    if run.model_id:
        cmd.extend(["--model", validated_subprocess_model_reference(run.model_id)])

    return cmd


def _test_environment(run: BenchmarkRun) -> dict[str, str]:
    """Give the key of the gateway to a test of the gateway, and to no other program.

    Through the environment: arguments are visible to every program of the Mac.
    """
    environment = {name: value for name, value in os.environ.items() if name != GATEWAY_KEY_NAME}
    key = gateway_api_key() if run.target_type == "INSTANCE" else ""
    if key:
        environment[GATEWAY_KEY_NAME] = key
    return environment


def _mark_failed(run: BenchmarkRun, message: str) -> None:
    run.status = "FAILED"
    run.error_message = message[:2000]
    run.completed_at = timezone.now()
    run.save(update_fields=["status", "error_message", "completed_at"])


def _is_runner_alive(runner_pid: object) -> bool:
    if not isinstance(runner_pid, int) or runner_pid <= 0:
        return False
    try:
        os.kill(runner_pid, 0)
    except OSError:
        return False
    return True


def fail_orphaned_benchmark_runs() -> int:
    """Fail PENDING/RUNNING runs whose runner process exited (restart, crash).

    Benchmarks run in a daemon thread of the process that started them; when
    that process dies nothing else would ever finish the row.
    """
    interrupted = 0
    for run in BenchmarkRun.objects.filter(status__in=("PENDING", "RUNNING")):
        if _is_runner_alive((run.params or {}).get(_RUNNER_PID_PARAM)):
            continue
        _mark_failed(run, "Interrupted: the process running this benchmark exited.")
        interrupted += 1
    return interrupted


def execute_perf_benchmark(run: BenchmarkRun) -> None:
    """Run llmbench synchronously and persist results on the run."""
    output_path = _benchmark_output_path(run.id)

    try:
        run.status = "RUNNING"
        run.save(update_fields=["status"])

        result = subprocess.run(
            _build_command(run, output_path),
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=BENCHMARK_TIMEOUT_SECONDS,
            env=_test_environment(run),
        )

        if result.returncode != 0:
            stderr = (result.stderr or result.stdout or "Benchmark failed").strip()
            _mark_failed(run, stderr)
            return

        if not output_path.exists():
            _mark_failed(run, "Benchmark finished but output file is missing.")
            return

        with open(output_path, encoding="utf-8") as handle:
            run.results = json.load(handle)

        no_answer = no_answer_reason(run.results)
        if no_answer:
            run.save(update_fields=["results"])
            _mark_failed(run, no_answer)
            return

        run.status = "COMPLETED"
        run.error_message = ""
        run.completed_at = timezone.now()
        run.save(update_fields=["results", "status", "error_message", "completed_at"])
    except subprocess.TimeoutExpired:
        run.refresh_from_db()
        _mark_failed(run, "Benchmark timed out after 1 hour.")
    except Exception as exc:
        run.refresh_from_db()
        _mark_failed(run, public_error_message(exc, fallback="Benchmark failed."))


def execute_conversation_benchmark(run: BenchmarkRun) -> None:
    """Talk with the model for longer and longer, and keep what each message cost."""
    params = run.params or {}
    is_ours = run.target_type == "INSTANCE"
    try:
        run.status = "RUNNING"
        run.save(update_fields=["status"])
        host = str(params["host"]) if is_ours else validate_benchmark_endpoint_host(str(params["host"]))
        url = validated_gateway_chat_completions_url(host, int(params["port"]))
        url += f"?{UNCOUNTED}" if is_ours else ""
        # The key of the gateway is never given to another program.
        with httpx.Client(headers=gateway_auth_headers() if is_ours else {}) as client:
            measured = measure_conversation(
                ask_server(client, url, run.model_id),
                str(params["conversation"]),
                context_tokens(run.instance) if run.instance else None,
            )
        run.results = {"conversation": measured, "warnings": measured.pop("warnings")}
        run.status = "COMPLETED"
        run.error_message = ""
        run.completed_at = timezone.now()
        run.save(update_fields=["results", "status", "error_message", "completed_at"])
    except Exception as exc:
        run.refresh_from_db()
        _mark_failed(run, public_error_message(exc, fallback="Benchmark failed."))


def _benchmark_thread(run_id: int) -> None:
    run = BenchmarkRun.objects.get(id=run_id)
    if (run.params or {}).get("conversation"):
        execute_conversation_benchmark(run)
    else:
        execute_perf_benchmark(run)


def _quality_thread(run_id: int) -> None:
    run = BenchmarkRun.objects.get(id=run_id)
    execute_quality_benchmark(run)


def _perf_headline(run: BenchmarkRun) -> dict[str, Any]:
    summary = run.summaries[0] if run.summaries else {}
    return {
        "ttft_p50_ms": summary.get("ttft_p50_ms"),
        "aggregate_tps": summary.get("aggregate_tps"),
        "scenario": summary.get("scenario"),
    }


def _create_child_run(parent: BenchmarkRun, benchmark_kind: str) -> BenchmarkRun:
    return BenchmarkRun.objects.create(
        parent_run=parent,
        benchmark_kind=benchmark_kind,
        target_type=parent.target_type,
        instance=parent.instance,
        endpoint_url=parent.endpoint_url,
        model_id=parent.model_id,
        params=parent.params,
        status="PENDING",
    )


def _complete_thread(parent_id: int) -> None:
    parent = BenchmarkRun.objects.get(id=parent_id)
    parent.status = "RUNNING"
    parent.save(update_fields=["status"])

    perf_run = _create_child_run(parent, "PERF")
    execute_perf_benchmark(perf_run)
    perf_run.refresh_from_db()
    if perf_run.status != "COMPLETED":
        _mark_failed(parent, f"Performance phase failed: {perf_run.error_message}")
        return

    quality_run = _create_child_run(parent, "QUALITY")
    execute_quality_benchmark(quality_run)
    quality_run.refresh_from_db()
    if quality_run.status != "COMPLETED":
        _mark_failed(parent, f"Quality phase failed: {quality_run.error_message}")
        return

    parent.results = {
        "benchmark_kind": "COMPLETE",
        "perf_run_id": perf_run.id,
        "quality_run_id": quality_run.id,
        "perf_summary": _perf_headline(perf_run),
        "perf_summaries": perf_run.summaries,
        "quality_summary": quality_run.results.get("metrics", {}) if quality_run.results else {},
        "quality_results": quality_run.results or {},
    }
    parent.status = "COMPLETED"
    parent.error_message = ""
    parent.completed_at = timezone.now()
    parent.save(update_fields=["results", "status", "error_message", "completed_at"])


def _gateway_benchmark_endpoint() -> tuple[str, int]:
    """Host/port for INSTANCE benchmarks (always via the Nadir gateway)."""
    raw_host = str(settings.NADIR_GATEWAY_HOST or "127.0.0.1").strip()
    connect_host = "127.0.0.1" if raw_host == "0.0.0.0" else raw_host
    safe_host = validate_outbound_http_host(connect_host)
    return safe_host, int(settings.NADIR_GATEWAY_PORT)


def _resolve_target(
    target_type: str,
    instance_id: int | None,
    host: str | None,
    port: int | None,
) -> tuple[str, int, InferenceInstance | None]:
    if target_type == "INSTANCE":
        if instance_id is None:
            raise ValueError("Select a running MLX instance.")
        instance = InferenceInstance.objects.get(id=instance_id)
        if instance.status != "RUNNING":
            raise ValueError("The selected instance must be RUNNING.")
        if instance.launch_mode not in ("TEXT", "MULTIMODAL"):
            raise ValueError("Benchmark is only available for TEXT or MULTIMODAL instances.")
        gateway_host, gateway_port = _gateway_benchmark_endpoint()
        return gateway_host, gateway_port, instance

    if not host or not host.strip():
        raise ValueError("Host is required for a custom endpoint.")
    if port is None:
        raise ValueError("Port is required for a custom endpoint.")

    safe_host = validate_benchmark_endpoint_host(host.strip())
    if port < 1 or port > 65535:
        raise ValueError("Port must be between 1 and 65535.")
    return safe_host, port, None


def _parse_concurrency(raw_value: str) -> list[int]:
    levels = [int(part.strip()) for part in raw_value.split(",") if part.strip()]
    if not levels:
        raise ValueError("Provide at least one concurrency level.")
    if any(level < 1 for level in levels):
        raise ValueError("Concurrency levels must be positive integers.")
    return levels


def _default_model_id_for_instance(instance: InferenceInstance) -> str:
    """Return the gateway alias used as the OpenAI model id for this instance."""
    return instance_gateway_alias(instance)


def resolve_benchmark_model_id(
    host: str,
    port: int,
    instance: InferenceInstance | None,
    user_model_id: str,
) -> str:
    """Resolve the model ID passed to llmbench.

  INSTANCE targets are benchmarked through the Nadir gateway; use the gateway
  alias (``server_config.model_id`` or folder name). ENDPOINT targets probe
  ``/v1/models`` when no model id is provided.
    """
    cleaned = user_model_id.strip()
    if cleaned:
        return cleaned

    if instance is not None and instance.launch_mode in ("TEXT", "MULTIMODAL"):
        return _default_model_id_for_instance(instance)

    safe_host = validate_outbound_http_host(host)
    safe_port = validated_launch_port(port)
    models_url = build_validated_http_url(safe_host, safe_port, "/v1/models")
    try:
        response = httpx.get(models_url, timeout=10)
        response.raise_for_status()
        models = response.json().get("data", [])
        if models:
            return str(models[0]["id"])
    except Exception:
        pass

    if instance is not None:
        return _default_model_id_for_instance(instance)

    raise ValueError(
        "Could not auto-detect model ID from /v1/models. "
        "Enter the model name manually (e.g. llama3 for Ollama)."
    )


def _specialized_to_test(
    instance: InferenceInstance | None, model_id: str, chosen: str,
) -> SpecializedModel | None:
    """The specialized model that the test asks for, written or chosen.

    Raises:
        ValueError: the chosen one does not exist.
    """
    if instance is None:
        return None
    if model_id.strip():
        return find_specialized(instance.server_config, model_id)
    if not chosen.strip():
        return None
    special = find_specialized(instance.server_config, chosen)
    if special is None:
        raise ValueError(f"{instance.model_name} has no specialized model named '{chosen.strip()}'.")
    return special


def _check_translation(instance: InferenceInstance | None, special: SpecializedModel | None, kind: str) -> None:
    """A model made to translate answers no question, and needs its two languages.

    Raises:
        ValueError: with a message for the user.
    """
    translation = translation_of(instance) if instance else None
    if translation is None:
        return
    if kind != "PERF":
        raise ValueError("This model only translates: choose the speed test.")
    for option in (SOURCE_OPTION, TARGET_OPTION):
        if not (getattr(special, option, "") or getattr(translation, option)):
            raise ValueError("Choose the two languages in the options of this model first.")


def _start_benchmark_thread(run: BenchmarkRun) -> None:
    if run.benchmark_kind == "QUALITY":
        target = _quality_thread
    elif run.benchmark_kind == "COMPLETE":
        target = _complete_thread
    else:
        target = _benchmark_thread

    thread = threading.Thread(target=target, args=(run.id,), daemon=True)
    thread.start()


def start_benchmark(
    target_type: str,
    instance_id: int | None,
    host: str | None,
    port: int | None,
    model_id: str,
    params: dict[str, Any],
    *,
    benchmark_kind: str = "PERF",
    specialized: str = "",
) -> BenchmarkRun:
    """``specialized``: test this other name of the instance. A written ``model_id`` wins."""
    if benchmark_kind not in VALID_BENCHMARK_KINDS:
        raise ValueError("Invalid benchmark kind.")

    resolved_host, resolved_port, instance = _resolve_target(
        target_type,
        instance_id,
        host,
        port,
    )

    full_params = {
        **params,
        "host": resolved_host,
        "port": resolved_port,
        _RUNNER_PID_PARAM: os.getpid(),
    }
    if instance is not None:
        full_params["draft_profile"] = draft_profile_from_server_config(
            instance.server_config or {},
        )
    endpoint_url = f"http://{resolved_host}:{resolved_port}"
    special = _specialized_to_test(instance, model_id, specialized)
    _check_translation(instance, special, benchmark_kind)
    if special is not None:
        # Kept with the run: the name can change or disappear later.
        full_params["specialized"] = {"name": special.name, "reasoning": special.reasoning}
    resolved_model_id = resolve_benchmark_model_id(
        resolved_host,
        resolved_port,
        instance,
        special.name if special else model_id,
    )

    run = BenchmarkRun.objects.create(
        benchmark_kind=benchmark_kind,
        target_type=target_type,
        instance=instance,
        endpoint_url=endpoint_url,
        model_id=resolved_model_id,
        params=full_params,
        status="PENDING",
    )

    _start_benchmark_thread(run)
    return run


def _validate_endpoint_target(target_type: str, host: str) -> None:
    if target_type != "ENDPOINT":
        return
    if not benchmark_endpoint_enabled():
        raise ValueError(
            "Custom endpoint benchmarks are disabled. Use a running MLX instance."
        )
    validate_benchmark_endpoint_host(host)


def conversation_params(length: str) -> dict[str, Any]:
    """Settings of a test of a long conversation.

    Raises:
        ValueError: unknown length.
    """
    if length not in LENGTHS:
        raise ValueError(f"A long conversation is {' or '.join(LENGTHS)}.")
    return {"conversation": length}


def parse_benchmark_form(data: dict[str, str]) -> dict[str, Any]:
    target_type = data.get("target_type", "INSTANCE")
    if target_type not in {"INSTANCE", "ENDPOINT"}:
        raise ValueError("Invalid target type.")

    benchmark_kind = str(data.get("benchmark_kind", "PERF")).strip().upper()
    is_conversation = benchmark_kind == CONVERSATION_KIND
    if not is_conversation and benchmark_kind not in VALID_BENCHMARK_KINDS:
        raise ValueError("Invalid benchmark kind.")

    endpoint_host = data.get("endpoint_host", "localhost").strip()
    _validate_endpoint_target(target_type, endpoint_host)

    # "12" is a model, "12:support" one of its specialized models.
    instance_id_raw, _, specialized = data.get("instance_id", "").strip().partition(":")
    instance_id = int(instance_id_raw) if instance_id_raw else None

    port_raw = data.get("endpoint_port", "").strip()
    port = int(port_raw) if port_raw else None

    categories = data.getlist("categories") if hasattr(data, "getlist") else []
    if not categories:
        categories = ["medium"]

    num_requests = int(data.get("num_requests", "5"))
    if num_requests < 1:
        raise ValueError("Number of requests must be at least 1.")
    if num_requests > BENCHMARK_MAX_REQUESTS_PER_SCENARIO:
        raise ValueError(
            f"Number of requests cannot exceed {BENCHMARK_MAX_REQUESTS_PER_SCENARIO} per scenario."
        )

    quality_preset = str(data.get("quality_preset", "industry_lite")).strip() or "industry_lite"

    return {
        "target_type": target_type,
        "benchmark_kind": "PERF" if is_conversation else benchmark_kind,
        "instance_id": instance_id,
        "specialized": specialized,
        "host": endpoint_host,
        "port": port,
        "model_id": data.get("model_id", "").strip(),
        "params": conversation_params(data.get("conversation", "quick")) if is_conversation else {
            "concurrency": _parse_concurrency(data.get("concurrency", "1,4")),
            "categories": categories,
            "num_requests": num_requests,
            "temperature": 0.0,
            "quality_preset": quality_preset,
        },
    }
