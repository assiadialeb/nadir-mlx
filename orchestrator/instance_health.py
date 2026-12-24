"""Health probing for inference instances."""

from __future__ import annotations

import os
import ssl
import time
from typing import Any, Literal

import httpx
from django.utils import timezone

from orchestrator.env_utils import env_int, env_str
from orchestrator.instance_locks import is_slot_lock_held_elsewhere
from orchestrator.models import InferenceInstance
from orchestrator.security_utils import build_validated_http_url, validate_server_bind_host
from orchestrator.server_manager import (
    _find_listener_pids,
    check_instance_status,
    is_instance_process,
    is_stop_in_progress,
)

HealthStatus = Literal["HEALTHY", "DEGRADED", "DOWN", "UNKNOWN"]

HEALTH_PATH = "/health"
HEALTH_TIMEOUT_SECONDS = 2.0
GENERATION_PROBE_TIMEOUT_SECONDS = 30.0
# Models answer on plain http. Without this, httpx loads all the certificates at each check:
# this one has none, so it would refuse any https address.
_NO_CERTIFICATES = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
_last_generation_probe_at: dict[int, float] = {}


def _connect_host(instance: InferenceInstance) -> str:
    raw_host = str((instance.server_config or {}).get("host") or "127.0.0.1")
    if raw_host == "0.0.0.0":
        return "127.0.0.1"
    return validate_server_bind_host(raw_host)


def _inference_auth_headers() -> dict[str, str]:
    from orchestrator.env_utils import env_str

    key = env_str("NADIR_INFERENCE_API_KEY", "")
    if not key:
        return {}
    return {"Authorization": f"Bearer {key}"}


def _still_loads_its_model(response: httpx.Response) -> bool:
    """mlx-vlm answers /health while it loads the model, and refuses requests until then."""
    try:
        body = response.json()
    except ValueError:
        return False
    return isinstance(body, dict) and body.get("preload_in_progress") is True


def probe_http_health(instance: InferenceInstance) -> bool:
    """Return True when the instance responds on /health and its model is loaded."""
    url = build_validated_http_url(_connect_host(instance), instance.port, HEALTH_PATH)
    try:
        response = httpx.get(
            url,
            timeout=HEALTH_TIMEOUT_SECONDS,
            headers=_inference_auth_headers(),
            verify=_NO_CERTIFICATES,
        )
        return response.status_code < 500 and not _still_loads_its_model(response)
    except httpx.HTTPError:
        return False


def _generation_probe_payload(launch_mode: str) -> tuple[str, dict[str, Any]] | None:
    if launch_mode in ("TEXT", "MULTIMODAL"):
        return "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "ok"}],
            "max_tokens": 1,
        }
    if launch_mode == "EMBEDDING":
        return "/v1/embeddings", {"input": "health probe"}
    if launch_mode == "RERANKER":
        return "/v1/rerank", {
            "query": "health",
            "documents": ["probe"],
        }
    return None


def deep_generation_health_enabled() -> bool:
    return env_str("NADIR_DEEP_INSTANCE_HEALTH", "") == "1"


def _generation_probe_interval_seconds() -> int:
    return max(30, env_int("NADIR_DEEP_HEALTH_INTERVAL_SECONDS", 300))


def _should_probe_generation(instance: InferenceInstance) -> bool:
    if not deep_generation_health_enabled():
        return False
    if instance.status != "RUNNING":
        return False
    if _generation_probe_payload(instance.launch_mode) is None:
        return False

    now = time.monotonic()
    last_probe = _last_generation_probe_at.get(instance.id, 0.0)
    return (now - last_probe) >= _generation_probe_interval_seconds()


def _ask_a_question(instance: InferenceInstance, timeout_seconds: float) -> httpx.Response | None:
    """Send the smallest request the gateway could send. None when this kind cannot be asked (voice, images)."""
    from orchestrator.gateway.selectors import _downstream_model

    probe = _generation_probe_payload(instance.launch_mode)
    if probe is None:
        return None
    path, payload = probe
    return httpx.post(
        build_validated_http_url(_connect_host(instance), instance.port, path),
        json={"model": _downstream_model(instance, instance.model_name), **payload},
        timeout=timeout_seconds,
        headers=_inference_auth_headers(),
        verify=_NO_CERTIFICATES,
    )


def probe_generation_health(instance: InferenceInstance) -> bool:
    """Return True when the model answers a minimal request, or is only busy.

    - 429: healthy. The engine works, it has too many requests at this moment.
    - 401: not healthy. The engine refuses the key of Nadir, so the gateway gets no answer either.
    - 503: not healthy. The engines of Nadir say so when their model is not loaded.
    - 400, 422 and the others: not healthy. mlx-vlm answers 400 when it cannot load the model.
    """
    try:
        response = _ask_a_question(instance, GENERATION_PROBE_TIMEOUT_SECONDS)
    except httpx.HTTPError:
        return False
    finally:
        _last_generation_probe_at[instance.id] = time.monotonic()
    return response is None or response.is_success or response.status_code == httpx.codes.TOO_MANY_REQUESTS


def why_no_answer(instance: InferenceInstance) -> str:
    """Ask a real question. Empty when the model answers, or when its kind cannot be asked (voice, images).

    Stricter than ``probe_generation_health``: a busy model did not answer. It also waits longer, because some engines
    load the model at the first question, and say only then that they cannot.
    """
    from orchestrator.server_manager import instance_ready_timeout_seconds

    try:
        response = _ask_a_question(instance, instance_ready_timeout_seconds())
    except httpx.HTTPError as error:
        return f"The model started, but it did not answer ({type(error).__name__})."
    if response is None or response.is_success:
        return ""
    return f"The model started, but it did not answer: {response.text[:300]}"


def evaluate_instance_health(instance: InferenceInstance) -> HealthStatus:
    """Derive health from process, port, and optional HTTP /health."""
    if instance.status in ("STOPPED", "FAILED"):
        return "DOWN" if instance.status == "FAILED" else "UNKNOWN"

    pid_alive = is_instance_process(instance.pid, instance.port)
    if instance.status == "LOADING":
        return "DEGRADED" if pid_alive else "DOWN"

    port_listening = bool(_find_listener_pids(instance.port))
    if not pid_alive and not port_listening:
        return "DOWN"

    healthy = (
        pid_alive
        and port_listening
        and probe_http_health(instance)
        and (not _should_probe_generation(instance) or probe_generation_health(instance))
    )
    return "HEALTHY" if healthy else "DEGRADED"


def refresh_instance_health(instance: InferenceInstance) -> HealthStatus:
    """Sync runtime status, update health fields, and persist."""
    # The actor holding the slot owns the row; observing mid-start would mark it FAILED.
    if is_stop_in_progress(instance) or is_slot_lock_held_elsewhere(instance.port):
        return instance.health_status or "UNKNOWN"

    check_instance_status(instance)
    instance.refresh_from_db(fields=["status", "pid", "stopped_at"])

    if instance.status in ("STOPPED", "FAILED"):
        health = "DOWN" if instance.status == "FAILED" else "UNKNOWN"
    else:
        health = evaluate_instance_health(instance)
        if health == "DOWN" and instance.status in ("RUNNING", "LOADING"):
            instance.status = "FAILED"
            instance.pid = None
            instance.stopped_at = timezone.now()

    instance.health_status = health
    instance.last_health_check_at = timezone.now()
    update_fields = ["health_status", "last_health_check_at"]
    if instance.status == "FAILED":
        update_fields.extend(["status", "pid", "stopped_at"])
    instance.save(update_fields=update_fields)
    return health


def refresh_all_instance_health() -> dict[str, int]:
    """Refresh health for every instance; return counts by status."""
    counts = {"HEALTHY": 0, "DEGRADED": 0, "DOWN": 0, "UNKNOWN": 0}
    for instance in InferenceInstance.objects.all().order_by("id"):
        status = refresh_instance_health(instance)
        counts[status] = counts.get(status, 0) + 1
    return counts


def should_skip_watchdog() -> bool:
    """Avoid background health loops outside the designated owner process.

    Only ``runserver`` and ``run_gateway`` may start watchdog / idle-offload /
    startup reconcile. Under ``manage.py serve``, ``NADIR_BACKGROUND_OWNER=gateway``
    further restricts ownership to the gateway child so the UI process stays idle.
    """
    import sys

    if os.environ.get("MLX_DISABLE_INSTANCE_WATCHDOG") == "1":
        return True
    # Whitelist: scripts, migrate, shell, createsuperuser, MCP, etc. never own loops.
    # (pytest is filtered in AppConfig.ready — keep this function unit-testable.)
    allowed = {"runserver", "run_gateway"}
    if not any(arg in sys.argv for arg in allowed):
        return True
    owner = (os.environ.get("NADIR_BACKGROUND_OWNER") or "").strip().lower()
    if owner == "gateway":
        return "run_gateway" not in sys.argv
    return False
