"""HTTP proxy helpers for chat and completion endpoints."""

from __future__ import annotations

from typing import Any

from starlette.responses import Response

from orchestrator.gateway.chat_extensions import has_vision_content, prepare_chat_upstream_body
from orchestrator.gateway.request_timing import reset_request_timing, start_request_timing
from orchestrator.gateway.router import (
    CHAT_COMPLETIONS_PATH,
    COMPLETIONS_PATH,
    GatewayRouteError,
    GatewayTarget,
)
from orchestrator.gateway.services.engine_gaps import check_chat_options, check_one_answer
from orchestrator.gateway.services.http_proxy import (
    forward_request_headers,
    proxy_json_post,
    proxy_sse_post,
    resolve_target_from_body,
    upstream_url_for_path,
    validate_target_launch_mode,
)
from orchestrator.gateway.services.protected_chat import ask_model, refuse_unprotected
from orchestrator.gateway.thinking_control import kwargs_from_openai_chat

CHAT_LAUNCH_MODES = frozenset({"TEXT", "MULTIMODAL"})
TEXT_ONLY_LAUNCH_MODES = frozenset({"TEXT"})


def validate_chat_target(target: GatewayTarget, body: dict[str, Any], endpoint_label: str) -> None:
    """Refuse what the model of this chat request cannot do, before the engine fails on it."""
    validate_target_launch_mode(target, CHAT_LAUNCH_MODES, endpoint_label)
    check_chat_options(body)
    if not target.reads_images and has_vision_content(body.get("messages")):
        raise GatewayRouteError(
            status_code=400,
            code="invalid_request",
            message=f"'{target.alias}' only reads text. Send the request without the image, or choose a model that reads images.",
            param="messages",
        )
    response_format = body.get("response_format")
    if not target.refuses_json or not isinstance(response_format, dict):
        return
    if response_format.get("type") in (None, "text"):
        return
    raise GatewayRouteError(
        status_code=400,
        code="invalid_request",
        message=(
            f"'{target.alias}' runs in Text mode with a draft model, which cannot impose a JSON format. "
            "Remove the draft model from the options of this model, or send the request without "
            "the format and ask for JSON in the message."
        ),
        param="response_format",
    )


def _force_usage_for_telemetry() -> bool:
    from django.conf import settings

    from orchestrator.env_utils import env_bool
    from orchestrator.gateway.request_timing import get_active_collector, telemetry_enabled

    if get_active_collector() is None and not telemetry_enabled():
        return False
    return env_bool(
        "NADIR_GATEWAY_TELEMETRY_FORCE_USAGE",
        bool(getattr(settings, "NADIR_GATEWAY_TELEMETRY_FORCE_USAGE", True)),
    )


def _client_requested_include_usage(body: dict[str, Any]) -> bool:
    options = body.get("stream_options")
    return isinstance(options, dict) and bool(options.get("include_usage"))


def _configure_openai_stream_telemetry(collector: Any, body: dict[str, Any]) -> bool:
    """Force upstream usage for telemetry; strip usage-only chunks unless client opted in."""
    force = _force_usage_for_telemetry()
    if collector is not None and force and not _client_requested_include_usage(body):
        collector.strip_usage_only = True
    return force


async def proxy_chat_completions(body: dict[str, Any], headers: Any) -> Response:
    """Proxy a chat completion request to a TEXT or MULTIMODAL instance."""
    stream = bool(body.get("stream"))
    collector = start_request_timing(endpoint=CHAT_COMPLETIONS_PATH, stream=stream)
    try:
        target = await resolve_target_from_body(body)
        validate_chat_target(target, body, "chat completions")
        force_usage = _configure_openai_stream_telemetry(collector, body)
        response = await ask_model(
            target, body, body, headers, thinking=kwargs_from_openai_chat(body), include_usage=force_usage
        )
        if stream and response.status_code >= 400:
            reset_request_timing(collector)
        return response
    finally:
        # Non-stream: finalize now. Stream: finalize in proxy_sse_post iter_chunks.
        if not stream:
            reset_request_timing(collector)


def _refuse_specialized(target: GatewayTarget) -> None:
    """This old route sends a raw text: there is no place for the instructions of the model."""
    if target.special:
        raise GatewayRouteError(
            status_code=400,
            code="unsupported_endpoint",
            message=f"'{target.alias}' has its own instructions: use /v1/chat/completions.",
        )


async def proxy_text_completions(body: dict[str, Any], headers: Any) -> Response:
    """Proxy a legacy text completion request to a TEXT instance."""
    stream = bool(body.get("stream"))
    collector = start_request_timing(endpoint=COMPLETIONS_PATH, stream=stream)
    try:
        target = await resolve_target_from_body(body)
        validate_target_launch_mode(target, TEXT_ONLY_LAUNCH_MODES, "text completions")
        _refuse_specialized(target)
        refuse_unprotected(target)
        check_one_answer(body)
        force_usage = _configure_openai_stream_telemetry(collector, body)
        upstream_body = prepare_chat_upstream_body(
            body,
            target.upstream_model,
            force_include_usage=force_usage,
            chat_template_kwargs=kwargs_from_openai_chat(body),
        )
        request_headers = forward_request_headers(headers)
        url = upstream_url_for_path(target, COMPLETIONS_PATH)

        if stream:
            return await proxy_sse_post(target, url, upstream_body, request_headers)
        return await proxy_json_post(target, url, upstream_body, request_headers)
    finally:
        if not stream:
            reset_request_timing(collector)
