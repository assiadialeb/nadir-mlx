"""Tells an app what its request cost, in the ``usage`` of the answer (MLX-272).

The amount is that of the Usage page: it comes from the lines that the request gave to the register, with those of the
tools that Nadir ran and of the summary that it wrote. Without a price, nothing is added: zero would say that it is free.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Awaitable, Sequence
from contextlib import aclosing
from typing import Any

from asgiref.sync import sync_to_async
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.responses import Response

from orchestrator import budgets, costs
from orchestrator.gateway.metering import lines_of_the_request
from orchestrator.models import UsageLine

logger = logging.getLogger(__name__)

_USAGE = b'"usage"'


async def with_cost(answer: Awaitable[Response]) -> Response:
    """The ``answer`` of an API of OpenAI, with its cost beside its tokens."""
    lines = lines_of_the_request()
    # Those before belong to another request.
    start = len(lines)
    response = await answer
    if response.status_code >= 400 or not budgets.accounts().prices:
        return response
    if isinstance(response, StreamingResponse):
        response.body_iterator = _stream(response.body_iterator, lines, start)
    elif isinstance(response, JSONResponse) and _USAGE in response.body and (cost := await _cost(lines[start:])):
        response.body = response.render(_priced(json.loads(response.body), cost))
        response.headers["content-length"] = str(len(response.body))
    return response


async def _stream(chunks: AsyncIterator[bytes], lines: list[UsageLine], start: int) -> AsyncIterator[bytes]:
    """The last count waits for the end of the request, a moment later: its cost is only known then."""
    held: list[bytes] = []
    async with aclosing(chunks):
        async for chunk in chunks:
            if held or _is_last_count(chunk):
                held.append(chunk)
            else:
                yield chunk
    if held:
        end, cost = b"".join(held), await _cost(lines[start:])
        yield b"".join(_priced_line(line, cost) for line in end.splitlines(keepends=True)) if cost else end


async def _cost(lines: Sequence[UsageLine]) -> dict[str, Any]:
    try:
        return await sync_to_async(_read_cost, thread_sensitive=False)(lines)
    except Exception:
        # The answer is more important than its cost.
        logger.exception("The cost of a request could not be told to the app")
        return {}


def _read_cost(lines: Sequence[UsageLine]) -> dict[str, Any]:
    cost = costs.cost_of_lines(lines)
    return {} if cost is None else {"cost": float(cost), "currency": costs.currency()}


def _priced(payload: Any, cost: dict[str, Any]) -> Any:
    owner = _owner_of_usage(payload)
    if owner is not None:
        owner["usage"] = {**owner["usage"], **cost}
    return payload


def _owner_of_usage(payload: Any) -> dict[str, Any] | None:
    """The answer itself or, in the events of the Responses API, what they hold."""
    if isinstance(payload, dict):
        for owner in (payload, payload.get("response")):
            if isinstance(owner, dict) and isinstance(owner.get("usage"), dict):
                return owner
    return None


def _payload(line: bytes) -> Any:
    if not line.startswith(b"data:") or _USAGE not in line:
        return None
    try:
        return json.loads(line[5:])
    except json.JSONDecodeError:
        return None


def _is_last_count(chunk: bytes) -> bool:
    """Some engines count after each word: these pieces do not wait."""
    if _USAGE not in chunk:
        return False
    owners = [_owner_of_usage(_payload(line)) for line in chunk.splitlines()]
    return any(
        owner is not None and all(choice.get("finish_reason") for choice in owner.get("choices") or []) for owner in owners
    )


def _priced_line(line: bytes, cost: dict[str, Any]) -> bytes:
    payload = _payload(line)
    if _owner_of_usage(payload) is None:
        return line
    end = line[len(line.rstrip(b"\r\n")):]
    return b"data: " + json.dumps(_priced(payload, cost), separators=(",", ":")).encode() + end
