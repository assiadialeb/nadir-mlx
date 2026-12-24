"""Refuses a request above the budget, or above the number of requests at once of a person (MLX-207)."""

from __future__ import annotations

from collections import Counter
from contextvars import ContextVar

from starlette.types import ASGIApp, Receive, Scope, Send

from orchestrator.gateway.caller import current_caller
from orchestrator.gateway.router import GatewayRouteError

RETRY_AFTER_SECONDS = 5

# The requests in progress of each person, in this gateway. Only its loop changes them.
_in_progress: Counter[int] = Counter()
# The person whose place this request holds. A list, because the parts of a request share it.
_held: ContextVar[list[int] | None] = ContextVar("nadir_gateway_held", default=None)


def check_limits() -> None:
    """Before a model starts to work, or wakes up. The request keeps its place until the end of its answer."""
    caller = current_caller()
    if caller.refusal:
        raise GatewayRouteError(
            # Without this header, the usual libraries send the request again at once.
            429, "insufficient_quota", caller.refusal, headers={"x-should-retry": "false"},
        )
    held = _held.get()
    if caller.person_id is None or caller.is_job or held is None or held:
        return
    limit = caller.requests_at_once
    if limit is not None and _in_progress[caller.person_id] >= limit:
        raise GatewayRouteError(
            429, "rate_limit_exceeded", f"You can send {limit} request{'s' if limit > 1 else ''} at once. Wait for the end of an answer.",
            headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
        )
    _in_progress[caller.person_id] += 1
    held.append(caller.person_id)


class PlacesMiddleware:
    """Gives the place back when the answer is over, or when the app has left."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        held: list[int] = []
        _held.set(held)
        try:
            await self.app(scope, receive, send)
        finally:
            for person in held:
                _in_progress[person] -= 1
                if not _in_progress[person]:
                    del _in_progress[person]
