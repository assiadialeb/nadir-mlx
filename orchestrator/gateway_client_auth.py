"""Shared client auth headers for calling the Nadir gateway."""

from __future__ import annotations

from orchestrator.secret_store import GATEWAY_KEY_NAME, secret_value


# With the key of the administrator: the person for whom Nadir runs an overnight job.
PERSON_HEADER = "X-Nadir-Person"
# With the same key: this request is a measure of Nadir, not somebody's use. In the address, because
# the public tests of Benchmarks cannot send a header without showing the key to every program of the Mac.
UNCOUNTED = "uncounted"


def gateway_api_key() -> str:
    """Return the gateway API key when configured (empty when auth is off)."""
    return secret_value(GATEWAY_KEY_NAME)


def gateway_auth_headers() -> dict[str, str]:
    """Authorization headers for OpenAI-compatible gateway clients."""
    key = gateway_api_key()
    if not key:
        return {}
    return {"Authorization": f"Bearer {key}"}
