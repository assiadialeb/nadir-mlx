"""OpenAI Files + Batches business logic (MLX-132)."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, BinaryIO

import httpx
from django.conf import settings
from django.db import transaction

from orchestrator.batch_file_store import (
    append_jsonl_bytes,
    batch_file_max_bytes,
    delete_storage_blob,
    is_valid_batch_file_id,
    new_file_id,
    new_storage_name,
    read_file_bytes,
    write_upload_bytes,
    write_upload_stream,
)
from orchestrator.env_utils import env_float
from orchestrator.gateway.gpu_scheduler import PRIORITY_HEADER, PRIORITY_BATCH
from orchestrator.gateway.router import CHAT_COMPLETIONS_PATH
from orchestrator.gateway.upstream_concurrency import batch_line_parallelism
from orchestrator.gateway_client_auth import PERSON_HEADER, gateway_api_key
from orchestrator.models import GatewayBatchFile, GatewayBatchJob, Person
from orchestrator.security_utils import build_validated_http_url, public_error_message, validated_launch_port

logger = logging.getLogger(__name__)

_progress_lock = threading.Lock()

ALLOWED_FILE_PURPOSES = frozenset({"batch"})
ALLOWED_BATCH_ENDPOINTS = frozenset({CHAT_COMPLETIONS_PATH})


@dataclass(frozen=True)
class BatchServiceError:
    message: str
    code: str = "invalid_request"
    status_code: int = 400


def create_batch_file(
    *, purpose: str, filename: str, data: bytes, person_id: int | None = None,
) -> GatewayBatchFile | BatchServiceError:
    if purpose not in ALLOWED_FILE_PURPOSES:
        return BatchServiceError(
            f"Unsupported purpose '{purpose}'. Only 'batch' is supported.",
            status_code=400,
        )
    if not data:
        return BatchServiceError("Empty file.", status_code=400)
    if len(data) > batch_file_max_bytes():
        return BatchServiceError("File too large.", code="payload_too_large", status_code=413)

    storage_name = new_storage_name()
    write_upload_bytes(storage_name, data)
    record = GatewayBatchFile.objects.create(
        file_id=new_file_id(),
        purpose=purpose,
        filename=filename or "upload.jsonl",
        bytes=len(data),
        storage_name=storage_name,
        person_id=person_id,
    )
    return record


def create_batch_file_from_stream(
    *,
    purpose: str,
    filename: str,
    readable: BinaryIO,
    person_id: int | None = None,
) -> GatewayBatchFile | BatchServiceError:
    if purpose not in ALLOWED_FILE_PURPOSES:
        return BatchServiceError(
            f"Unsupported purpose '{purpose}'. Only 'batch' is supported.",
            status_code=400,
        )
    storage_name = new_storage_name()
    try:
        total = write_upload_stream(
            storage_name,
            readable,
            max_bytes=batch_file_max_bytes(),
        )
    except ValueError:
        return BatchServiceError("File too large.", code="payload_too_large", status_code=413)
    if total == 0:
        delete_storage_blob(storage_name)
        return BatchServiceError("Empty file.", status_code=400)
    return GatewayBatchFile.objects.create(
        file_id=new_file_id(),
        purpose=purpose,
        filename=filename or "upload.jsonl",
        bytes=total,
        storage_name=storage_name,
        person_id=person_id,
    )


def get_batch_file(file_id: str, *, person_id: int | None = None) -> GatewayBatchFile | None:
    """A file of this person. None: of the administrator, who does not see those of the others."""
    if not is_valid_batch_file_id(file_id):
        return None
    return GatewayBatchFile.objects.filter(file_id=file_id, person_id=person_id).first()


def list_batch_files(
    *, limit: int = 100, after: str = "", person_id: int | None = None
) -> tuple[list[GatewayBatchFile], bool]:
    """A page of the files, the most recent first, and True if there are more."""
    files = GatewayBatchFile.objects.filter(person_id=person_id)
    return _page(files, limit, files.filter(file_id=after) if after else None)


def _page(rows: Any, limit: int, after: Any) -> tuple[list[Any], bool]:
    if after is not None:
        rows = rows.filter(pk__lt=after.values_list("pk", flat=True).first() or 0)
    cap = max(1, min(limit, 500))
    found = list(rows.order_by("-pk")[: cap + 1])
    return found[:cap], len(found) > cap


def delete_batch_file(file_id: str, *, person_id: int | None = None) -> BatchServiceError | None:
    record = get_batch_file(file_id, person_id=person_id)
    if record is None:
        return BatchServiceError("No such file object.", status_code=404)
    if GatewayBatchJob.objects.filter(input_file=record).exists():
        return BatchServiceError("File is attached to a batch job.", status_code=409)
    delete_storage_blob(record.storage_name)
    record.delete()
    return None


def read_batch_file_content(record: GatewayBatchFile) -> bytes | None:
    return read_file_bytes(record.storage_name)


def create_batch_job(
    *,
    input_file_id: str,
    endpoint: str,
    completion_window: str = "24h",
    person_id: int | None = None,
) -> GatewayBatchJob | BatchServiceError:
    if endpoint not in ALLOWED_BATCH_ENDPOINTS:
        return BatchServiceError(
            f"Unsupported batch endpoint '{endpoint}'.",
            status_code=400,
        )
    input_file = get_batch_file(input_file_id, person_id=person_id)
    if input_file is None:
        return BatchServiceError("Invalid input_file_id.", status_code=400)
    if input_file.purpose != "batch":
        return BatchServiceError("Input file purpose must be 'batch'.", status_code=400)

    return GatewayBatchJob.objects.create(
        batch_id=_new_batch_id(),
        input_file=input_file,
        endpoint=endpoint,
        completion_window=completion_window or "24h",
        status=GatewayBatchJob.STATUS_VALIDATING,
        person_id=person_id,
    )


def get_batch_job(batch_id: str, *, person_id: int | None = None) -> GatewayBatchJob | None:
    return GatewayBatchJob.objects.filter(batch_id=batch_id, person_id=person_id).select_related(
        "input_file",
        "output_file",
        "error_file",
    ).first()


def list_batch_jobs(
    *, limit: int = 100, after: str = "", person_id: int | None = None
) -> tuple[list[GatewayBatchJob], bool]:
    """A page of the jobs, the most recent first, and True if there are more."""
    jobs = GatewayBatchJob.objects.filter(person_id=person_id)
    page = jobs.select_related("input_file", "output_file", "error_file")
    return _page(page, limit, jobs.filter(batch_id=after) if after else None)


_FINISHED_STATUSES = frozenset(
    {
        GatewayBatchJob.STATUS_COMPLETED,
        GatewayBatchJob.STATUS_FAILED,
        GatewayBatchJob.STATUS_CANCELLED,
    }
)


def _request_cancellation(job: GatewayBatchJob) -> bool:
    """Cancel a waiting job, or ask a running one to stop; False if neither."""
    jobs = GatewayBatchJob.objects.filter(pk=job.pk)
    now = datetime.now(timezone.utc)
    if jobs.filter(status=GatewayBatchJob.STATUS_VALIDATING).update(
        status=GatewayBatchJob.STATUS_CANCELLED, cancelled_at=now
    ):
        return True
    return bool(
        jobs.filter(status=GatewayBatchJob.STATUS_IN_PROGRESS).update(
            status=GatewayBatchJob.STATUS_CANCELLING
        )
    )


def cancel_batch_job(batch_id: str, *, person_id: int | None = None) -> GatewayBatchJob | BatchServiceError:
    job = get_batch_job(batch_id, person_id=person_id)
    if job is None:
        return BatchServiceError("No such batch.", status_code=404)
    if job.status == GatewayBatchJob.STATUS_CANCELLING:
        return job
    if job.status not in _FINISHED_STATUSES:
        if _request_cancellation(job):
            return get_batch_job(batch_id, person_id=person_id) or job
        # The worker changed the status in between.
        job.refresh_from_db()
    if job.status in _FINISHED_STATUSES:
        return BatchServiceError("Batch already finished.", status_code=400)
    return job


def file_to_openai_dict(record: GatewayBatchFile) -> dict[str, Any]:
    created = record.created_at
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return {
        "id": record.file_id,
        "object": "file",
        "bytes": record.bytes,
        "created_at": int(created.timestamp()),
        "filename": record.filename,
        "purpose": record.purpose,
    }


def batch_to_openai_dict(job: GatewayBatchJob) -> dict[str, Any]:
    created = job.created_at
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    payload: dict[str, Any] = {
        "id": job.batch_id,
        "object": "batch",
        "endpoint": job.endpoint,
        "errors": _normalize_batch_errors(job.errors),
        "input_file_id": job.input_file.file_id,
        "completion_window": job.completion_window,
        "status": job.status,
        "output_file_id": job.output_file.file_id if job.output_file else None,
        "error_file_id": job.error_file.file_id if job.error_file else None,
        "created_at": int(created.timestamp()),
        "request_counts": job.request_counts or {"total": 0, "completed": 0, "failed": 0},
    }
    if job.completed_at:
        payload["completed_at"] = int(job.completed_at.timestamp())
    if job.in_progress_at:
        payload["in_progress_at"] = int(job.in_progress_at.timestamp())
    return payload


def process_pending_batch_jobs(*, max_jobs: int = 1) -> int:
    """Run up to ``max_jobs`` validating jobs (management command / cron)."""
    processed = 0
    attempts = 0
    cap = max(1, max_jobs)
    while processed < cap and attempts < cap * 3:
        attempts += 1
        job = (
            GatewayBatchJob.objects.filter(status=GatewayBatchJob.STATUS_VALIDATING)
            .order_by("created_at")
            .first()
        )
        if job is None:
            break
        if not _claim_batch_job(job.pk):
            continue
        _run_claimed_batch_job(job.pk)
        processed += 1
    return processed


def _claim_batch_job(job_pk: int) -> bool:
    now = datetime.now(timezone.utc)
    updated = GatewayBatchJob.objects.filter(
        pk=job_pk,
        status=GatewayBatchJob.STATUS_VALIDATING,
    ).update(
        status=GatewayBatchJob.STATUS_IN_PROGRESS,
        in_progress_at=now,
    )
    return updated == 1


def _run_claimed_batch_job(job_pk: int) -> None:
    job = GatewayBatchJob.objects.select_related("input_file").filter(pk=job_pk).first()
    if job is None or job.status != GatewayBatchJob.STATUS_IN_PROGRESS:
        return

    try:
        raw = read_batch_file_content(job.input_file)
        if raw is None:
            _fail_job(job, "Input file missing on disk.")
            return

        try:
            lines = _parse_jsonl_lines(raw)
        except ValueError as exc:
            _fail_job(job, str(exc))
            return

        counts = {"total": len(lines), "completed": 0, "failed": 0}
        GatewayBatchJob.objects.filter(pk=job.pk).update(request_counts=counts)
        _, counts, cancelled = _execute_batch_lines(job.pk, lines, counts)
        if not GatewayBatchJob.objects.filter(pk=job.pk).exists():
            return  # Its person was removed, and the job with them.
        if cancelled:
            _cancel_job(job, counts)
            return
        _complete_job(job, counts)
    except Exception as exc:
        logger.exception("Batch job %s failed unexpectedly", job_pk)
        job.refresh_from_db()
        if job.status == GatewayBatchJob.STATUS_IN_PROGRESS:
            _fail_job(job, public_error_message(exc, fallback="Batch worker failed."))


def _run_batch_line_task(
    index: int,
    line: dict[str, Any],
    *,
    cancel_event: threading.Event,
    person_id: int | None = None,
) -> tuple[int, dict[str, Any] | None]:
    if cancel_event.is_set():
        return index, None
    custom_id = str(line.get("custom_id") or f"line-{index + 1}")
    try:
        return index, _process_batch_line(line, line_no=index + 1, person_id=person_id)
    except Exception as exc:
        logger.exception("Batch line %s failed", custom_id)
        return index, {"custom_id": custom_id, "error": {"message": str(exc)}}


def _record_batch_line_result(
    results: list[dict[str, Any] | None],
    counts: dict[str, int],
    index: int,
    result: dict[str, Any] | None,
) -> bool:
    """Store one line outcome. Returns True when the worker returned a stop sentinel."""
    if result is None:
        return True
    results[index] = result
    if result.get("error"):
        counts["failed"] += 1
    else:
        counts["completed"] += 1
    return False


def _completed_in_order(futures: list[Future[Any]]) -> Iterator[Future[Any]]:
    """Like ``as_completed``, but lines that are ready together keep the input order."""
    pending = set(futures)
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        yield from (future for future in futures if future in done)


def _execute_batch_lines(
    job_pk: int,
    lines: list[dict[str, Any]],
    counts: dict[str, int],
) -> tuple[list[str], dict[str, int], bool]:
    if not lines:
        return [], counts, False

    workers = max(1, min(batch_line_parallelism(), len(lines)))
    results: list[dict[str, Any] | None] = [None] * len(lines)
    cancelled = False
    cancel_event = threading.Event()
    person_id = GatewayBatchJob.objects.filter(pk=job_pk).values_list("person_id", flat=True).first()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_run_batch_line_task, idx, line, cancel_event=cancel_event, person_id=person_id)
            for idx, line in enumerate(lines)
        ]
        for future in _completed_in_order(futures):
            try:
                index, result = future.result()
            except Exception:
                logger.exception("Batch worker thread failed for job %s", job_pk)
                cancelled = True
                break
            if _record_batch_line_result(results, counts, index, result):
                cancelled = True
                break
            if result is not None:
                _persist_batch_line(job_pk, result, counts)
            if _batch_cancel_requested(job_pk):
                cancel_event.set()
                cancelled = True
                for pending in futures:
                    pending.cancel()
                break

    return [], counts, cancelled


def _batch_cancel_requested(job_pk: int) -> bool:
    """True too when the job is gone: its person was removed."""
    status = GatewayBatchJob.objects.filter(pk=job_pk).values_list("status", flat=True).first()
    return status in (None, GatewayBatchJob.STATUS_CANCELLING)


def _parse_jsonl_lines(raw: bytes) -> list[dict[str, Any]]:
    try:
        text = raw.decode("utf-8-sig")  # Windows adds a mark at the start.
    except UnicodeDecodeError as exc:
        raise ValueError("The input file must be in UTF-8.") from exc
    lines: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"JSONL line {line_no} must be an object.")
        lines.append(parsed)
    if not lines:
        raise ValueError("Input JSONL is empty.")
    return lines


def _process_batch_line(line: dict[str, Any], *, line_no: int, person_id: int | None = None) -> dict[str, Any]:
    custom_id = str(line.get("custom_id") or f"line-{line_no}")
    body = line.get("body")
    if not isinstance(body, dict):
        return {"custom_id": custom_id, "error": {"message": "Missing body object."}}
    url = str(line.get("url") or CHAT_COMPLETIONS_PATH)
    if url != CHAT_COMPLETIONS_PATH:
        return {
            "custom_id": custom_id,
            "error": {"message": f"Unsupported url '{url}'."},
        }
    # The answer goes to a file: never in pieces.
    whole = {name: value for name, value in body.items() if name not in ("stream", "stream_options")}
    return _post_chat_completion(custom_id, whole, person_id)


def local_gateway_url(path: str) -> str:
    """Address of a service of this gateway, from this Mac."""
    host = str(settings.NADIR_GATEWAY_HOST or "127.0.0.1").strip() or "127.0.0.1"
    if host in {"0.0.0.0", "::"}:
        host = "127.0.0.1"
    return build_validated_http_url(host, validated_launch_port(int(settings.NADIR_GATEWAY_PORT)), path)


def _post_chat_completion(custom_id: str, body: dict[str, Any], person_id: int | None = None) -> dict[str, Any]:
    timeout = env_float("NADIR_BATCH_LINE_TIMEOUT_SECONDS", 600.0)
    url = local_gateway_url(CHAT_COMPLETIONS_PATH)
    headers = {"Content-Type": "application/json", PRIORITY_HEADER: PRIORITY_BATCH}
    api_key = gateway_api_key()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-API-Key"] = api_key
    if person_id is not None:
        headers[PERSON_HEADER] = str(person_id)  # With the models that this person can use now.
    try:
        response = httpx.post(url, json=body, headers=headers, timeout=timeout)
    except httpx.HTTPError as exc:
        return {"custom_id": custom_id, "error": {"message": str(exc)}}
    if response.status_code >= 400:
        try:
            detail = response.json()
        except ValueError:
            detail = {"error": {"message": response.text}}
        return {"custom_id": custom_id, "error": detail.get("error", detail)}
    try:
        payload = response.json()
    except ValueError:
        return {"custom_id": custom_id, "error": {"message": "Invalid JSON response."}}
    return {"custom_id": custom_id, "response": {"status_code": response.status_code, "body": payload}}


def _complete_job(job: GatewayBatchJob, counts: dict[str, int]) -> None:
    now = datetime.now(timezone.utc)
    job.request_counts = counts
    job.status = GatewayBatchJob.STATUS_COMPLETED
    job.completed_at = now
    job.save(update_fields=["request_counts", "status", "completed_at"])


def _cancel_job(job: GatewayBatchJob, counts: dict[str, int]) -> None:
    now = datetime.now(timezone.utc)
    job.status = GatewayBatchJob.STATUS_CANCELLED
    job.cancelled_at = now
    job.request_counts = counts
    job.save(update_fields=["status", "cancelled_at", "request_counts"])


def _fail_job(job: GatewayBatchJob, message: str) -> None:
    job.status = GatewayBatchJob.STATUS_FAILED
    job.errors = _batch_errors_payload(message)
    job.completed_at = datetime.now(timezone.utc)
    job.save(update_fields=["status", "errors", "completed_at"])


def _persist_output_file(batch_id: str, suffix: str, data: bytes) -> GatewayBatchFile:
    storage_name = new_storage_name()
    write_upload_bytes(storage_name, data)
    filename = f"{batch_id}_{suffix}.jsonl"
    return GatewayBatchFile.objects.create(
        file_id=new_file_id(),
        purpose="batch",
        filename=filename,
        bytes=len(data),
        storage_name=storage_name,
    )


def _new_batch_id() -> str:
    return f"batch_{uuid.uuid4().hex}"


def _new_batch_line_id() -> str:
    return f"batch_req_{uuid.uuid4().hex[:24]}"


def _batch_errors_payload(message: str, *, code: str = "batch_failed") -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "code": code,
                "message": message,
                "param": None,
                "line": None,
            }
        ],
    }


def _normalize_batch_errors(errors: Any) -> Any:
    if errors is None:
        return None
    if isinstance(errors, dict) and errors.get("object") == "list":
        return errors
    if isinstance(errors, dict) and "message" in errors:
        return _batch_errors_payload(str(errors["message"]))
    return errors


def _format_openai_batch_line(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": _new_batch_line_id(),
        "custom_id": result.get("custom_id"),
        "response": result.get("response"),
        "error": result.get("error"),
    }


def _get_or_create_side_file(job: GatewayBatchJob, *, side: str) -> GatewayBatchFile:
    if side == "output" and job.output_file_id:
        return job.output_file  # type: ignore[return-value]
    if side == "error" and job.error_file_id:
        return job.error_file  # type: ignore[return-value]
    storage_name = new_storage_name()
    write_upload_bytes(storage_name, b"")
    filename = f"{job.batch_id}_{side}.jsonl"
    record = GatewayBatchFile.objects.create(
        file_id=new_file_id(),
        purpose="batch",
        filename=filename,
        bytes=0,
        storage_name=storage_name,
        person_id=job.person_id,
    )
    if side == "output":
        job.output_file = record
        job.save(update_fields=["output_file"])
    else:
        job.error_file = record
        job.save(update_fields=["error_file"])
    return record


def _persist_batch_line(
    job_pk: int,
    result: dict[str, Any],
    counts: dict[str, int],
) -> None:
    line = _format_openai_batch_line(result)
    encoded = json.dumps(line, separators=(",", ":")).encode("utf-8")
    with _progress_lock:
        job = GatewayBatchJob.objects.select_related("output_file", "error_file").filter(
            pk=job_pk
        ).first()
        if job is None or job.status not in {
            GatewayBatchJob.STATUS_IN_PROGRESS,
            GatewayBatchJob.STATUS_CANCELLING,
        }:
            return
        side = "error" if result.get("error") else "output"
        record = _get_or_create_side_file(job, side=side)
        new_size = append_jsonl_bytes(record.storage_name, encoded)
        GatewayBatchFile.objects.filter(pk=record.pk).update(bytes=new_size)
        GatewayBatchJob.objects.filter(pk=job_pk).update(request_counts=counts)


def _batch_file_still_referenced(record: GatewayBatchFile) -> bool:
    if GatewayBatchJob.objects.filter(input_file=record).exists():
        return True
    if GatewayBatchJob.objects.filter(output_file=record).exists():
        return True
    return GatewayBatchJob.objects.filter(error_file=record).exists()


def _delete_unreferenced_batch_file(record: GatewayBatchFile) -> None:
    if _batch_file_still_referenced(record):
        return
    storage_name = record.storage_name
    record.delete()
    delete_storage_blob(storage_name)


def _purge_one_expired_batch_job(job: GatewayBatchJob) -> bool:
    files = [job.input_file, job.output_file, job.error_file]
    try:
        with transaction.atomic():
            job.delete()
        for record in files:
            if record is None:
                continue
            _delete_unreferenced_batch_file(record)
        return True
    except Exception:
        logger.exception("Failed to purge expired batch job %s", job.batch_id)
        return False


def delete_work_of(person: Person) -> None:
    """Delete the files and the jobs of a person. The texts leave the disk once the removal is certain."""
    storage_names = list(person.batch_files.values_list("storage_name", flat=True))
    person.batch_jobs.all().delete()
    person.batch_files.all().delete()
    transaction.on_commit(lambda: [delete_storage_blob(name) for name in storage_names])


def purge_expired_batch_jobs() -> int:
    """Delete terminal batch jobs and blobs older than ``NADIR_BATCH_RETENTION_DAYS``."""
    days = env_float("NADIR_BATCH_RETENTION_DAYS", 30.0)
    if days <= 0:
        return 0
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    terminal = [
        GatewayBatchJob.STATUS_COMPLETED,
        GatewayBatchJob.STATUS_FAILED,
        GatewayBatchJob.STATUS_CANCELLED,
    ]
    candidates = list(
        GatewayBatchJob.objects.filter(status__in=terminal).select_related(
            "input_file",
            "output_file",
            "error_file",
        )
    )
    removed = 0
    for job in candidates:
        finished = job.completed_at or job.cancelled_at or job.created_at
        if finished.tzinfo is None:
            finished = finished.replace(tzinfo=timezone.utc)
        if finished >= cutoff:
            continue
        if _purge_one_expired_batch_job(job):
            removed += 1
    return removed


def reconcile_stale_in_progress_jobs() -> int:
    """Close the jobs that ran when Nadir stopped: they are not started again."""
    now = datetime.now(timezone.utc)
    jobs = GatewayBatchJob.objects
    cancelled = jobs.filter(status=GatewayBatchJob.STATUS_CANCELLING).update(
        status=GatewayBatchJob.STATUS_CANCELLED, cancelled_at=now
    )
    failed = jobs.filter(status=GatewayBatchJob.STATUS_IN_PROGRESS).update(
        status=GatewayBatchJob.STATUS_FAILED,
        completed_at=now,
        errors=_batch_errors_payload(
            "Nadir stopped during this job. The output file has the answers already written: send the other lines again."
        ),
    )
    return cancelled + failed
