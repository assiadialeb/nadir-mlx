"""On a helper: one request of the main Mac to one engine of this Mac (MLX-226).

The main Mac has applied the rules and counts the usage. This one chooses the engine that it names, wakes it, makes the
request wait with its own, and follows no place inside it. It writes nothing about it.
"""

from __future__ import annotations

import json
from contextlib import AsyncExitStack
from typing import Any

import httpx
from asgiref.sync import sync_to_async
from django.db.models import Q
from fastapi import Request
from starlette.responses import Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from orchestrator.answer_defaults import CHAT_MODES
from orchestrator.gateway.chat_extensions import refuse_engine_fields
from orchestrator.gateway.gpu_scheduler import PRIORITY_HEADER, parse_request_priority, set_request_priority
from orchestrator.gateway.http_client import get_http_client
from orchestrator.gateway.router import (
    AUDIO_SPEECH_PATH,
    AUDIO_TRANSCRIPTIONS_PATH,
    AUDIO_TRANSCRIPTIONS_STREAM_PATH,
    AUDIO_TRANSLATIONS_PATH,
    CHAT_COMPLETIONS_PATH,
    COMPLETIONS_PATH,
    COUNT_TOKENS_PATH,
    EMBEDDINGS_PATH,
    IMAGE_EDITS_PATH,
    IMAGE_VARIATIONS_PATH,
    IMAGES_PATH,
    RERANK_PATH,
    GatewayRouteError,
    GatewayTarget,
)
from orchestrator.gateway.routes.common import route_error_response
from orchestrator.gateway.services.anthropic_proxy import has_image_address
from orchestrator.gateway.services.http_proxy import (
    activity_heartbeat,
    forward_request_headers,
    passthrough_response_headers,
    prepare_upstream_body,
    touch_target_last_used_at,
    upstream_url_for_path,
)
from orchestrator.gateway.services.mode_proxy import gateway_transport_error, parse_multipart_payload
from orchestrator.gateway.services.request_media import with_media_inside
from orchestrator.gateway.upstream_concurrency import UpstreamQueueTimeoutError, upstream_concurrency_slot
from orchestrator.lifecycle_services import make_ready
from orchestrator.models import InferenceInstance

_CHAT = frozenset({CHAT_COMPLETIONS_PATH, COMPLETIONS_PATH, COUNT_TOKENS_PATH})
_PATHS = {
    **dict.fromkeys(CHAT_MODES, _CHAT),
    "EMBEDDING": {EMBEDDINGS_PATH},
    "RERANKER": {RERANK_PATH},
    "IMAGE": {IMAGES_PATH, IMAGE_EDITS_PATH, IMAGE_VARIATIONS_PATH},
    "TTS": {AUDIO_SPEECH_PATH},
    "STT": {AUDIO_TRANSCRIPTIONS_PATH, AUDIO_TRANSCRIPTIONS_STREAM_PATH, AUDIO_TRANSLATIONS_PATH},
}


async def use_engine(number: int, path: str, request: Request) -> Response:
    set_request_priority(parse_request_priority(request.headers.get(PRIORITY_HEADER)))
    try:
        target = await sync_to_async(_ready, thread_sensitive=False)(number)
        if path not in _PATHS[target.launch_mode]:
            raise GatewayRouteError(404, "unsupported_endpoint", "This model does not do that.")
        content = await _content(request, target, path)
    except GatewayRouteError as error:
        return route_error_response(error)
    held = AsyncExitStack()
    try:
        held.push_async_callback(touch_target_last_used_at, target)
        await held.enter_async_context(activity_heartbeat(target))
        await held.enter_async_context(upstream_concurrency_slot(target))
        client = get_http_client()
        answer = await client.send(client.build_request("POST", upstream_url_for_path(target, path), **content), stream=True)
        held.push_async_callback(answer.aclose)
    except BaseException as error:
        await held.aclose()
        if isinstance(error, (UpstreamQueueTimeoutError, httpx.HTTPError)):
            return gateway_transport_error(error)
        raise
    return _Answer(held, answer.aiter_bytes(), answer.status_code, passthrough_response_headers(answer.headers))


class _Answer(StreamingResponse):
    """Frees the engine at the end, even when the main Mac leaves before the first word."""

    def __init__(self, held: AsyncExitStack, *given: Any) -> None:
        super().__init__(*given)
        self._held = held

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with self._held:
            await super().__call__(scope, receive, send)


def _ready(number: int) -> GatewayTarget:
    rows = InferenceInstance.answering().filter(Q(pk=number) | Q(stand_in_for=number), mac__isnull=True)
    row = rows.order_by("-created_at").first()
    if row is None:
        raise GatewayRouteError(404, "model_not_found", "This model is no longer there.")
    return make_ready(row, "model")


async def _content(request: Request, target: GatewayTarget, path: str) -> dict[str, Any]:
    """The request for the engine. A main Mac that somebody else controls must not open the files of this one."""
    if request.headers.get("content-type", "").startswith("multipart/"):
        data, files = await parse_multipart_payload(await request.form(), target)
        return {"data": data, "files": files or None}
    try:
        body = json.loads(await request.body())
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise GatewayRouteError(400, "invalid_request", "Request body must be a JSON object.")
    if target.launch_mode in CHAT_MODES:
        refuse_engine_fields(body)
        body = await with_media_inside(body, may_fetch=False)
        if path == COUNT_TOKENS_PATH and has_image_address(body):
            raise GatewayRouteError(400, "invalid_request", "An image must be inside the request.")
    return {"json": prepare_upstream_body(body, target), "headers": forward_request_headers(request.headers)}
