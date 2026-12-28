"""OpenAI Responses API façade routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from orchestrator.gateway.answer_cost import with_cost
from orchestrator.gateway.auth import identify_caller
from orchestrator.gateway.router import GatewayRouteError
from orchestrator.gateway.routes.common import parse_json_body, route_error_response
from orchestrator.gateway.services.responses_proxy import proxy_responses_create

router = APIRouter(dependencies=[Depends(identify_caller)])


@router.post("/v1/responses")
async def create_response(request: Request):
    body = await parse_json_body(request)
    if isinstance(body, JSONResponse):
        return body
    try:
        return await with_cost(proxy_responses_create(body, request.headers))
    except GatewayRouteError as exc:
        return route_error_response(exc)
