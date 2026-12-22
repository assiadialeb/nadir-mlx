"""Optional API-key authentication for the Nadir gateway."""

from __future__ import annotations

from fastapi import Header

from orchestrator.env_utils import env_str
from orchestrator.gateway.router import GatewayRouteError
from orchestrator.secret_store import GATEWAY_KEY_NAME, expected_key
from orchestrator.security_utils import api_keys_match, extract_bearer_token, is_loopback_bind_host


def verify_gateway_api_key(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Require NADIR_GATEWAY_API_KEY when configured (OpenAI-compatible clients)."""
    expected = expected_key(GATEWAY_KEY_NAME)
    # Without a key, only a gateway limited to this machine is open.
    if not expected and is_loopback_bind_host(env_str("NADIR_GATEWAY_HOST", "127.0.0.1")):
        return

    token = extract_bearer_token(authorization) or (x_api_key or "").strip()
    if not expected or not api_keys_match(token, expected):
        raise GatewayRouteError(
            status_code=401,
            code="invalid_api_key",
            message="Invalid API key.",
        )
