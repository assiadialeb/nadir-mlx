"""What Nadir answers, or writes in its log, about a part that it cannot follow (MLX-190)."""

from __future__ import annotations

import logging
from functools import lru_cache

from orchestrator.gateway.router import GatewayRouteError

logger = logging.getLogger(__name__)


def refuse(field: str, reason: str) -> GatewayRouteError:
    """A 400 that names the field, in the message too: the errors of Anthropic have no other place."""
    return GatewayRouteError(status_code=400, code="invalid_request", message=f"{field}: {reason}", param=field)


@lru_cache(maxsize=256)
def warn_ignored(field: str) -> None:
    """Say once, in the log, that an option does nothing here."""
    logger.warning("Option of the request without effect on a local model: %r", field[:80])
