"""Open the dashboard from the desktop app, without a user account (MLX-154).

The app creates a secret at each launch and gives Nadir only its SHA-256, so the
environment holds nothing that opens the dashboard. The app exchanges the secret
for a link that works once; the link opens a session bound to that secret.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import re
import secrets
import threading
import time

from django.conf import settings
from django.contrib.auth import BACKEND_SESSION_KEY, HASH_SESSION_KEY, SESSION_KEY
from django.contrib.auth.backends import BaseBackend
from django.contrib.auth.models import AnonymousUser
from django.http import HttpRequest
from django.utils.crypto import salted_hmac

from orchestrator.security_utils import is_loopback_bind_host

APP_SECRET_HASH_ENV = "NADIR_APP_SECRET_SHA256"
LINK_SECONDS = 30
_BACKEND_PATH = "orchestrator.app_access.AppBackend"
_SHA256 = re.compile(r"[0-9a-f]{64}")

_links: dict[str, float] = {}
_links_lock = threading.Lock()


def _fingerprint() -> str:
    value = settings.NADIR_APP_SECRET_SHA256
    return value if _SHA256.fullmatch(value) else ""


def is_enabled() -> bool:
    """True when the desktop app started this Nadir."""
    return bool(_fingerprint())


def refuse_on_network(ui_host: str) -> bool:
    """Before the dashboard starts: on a network address, an account is required."""
    if not os.environ.get(APP_SECRET_HASH_ENV) or is_loopback_bind_host(ui_host):
        return False
    del os.environ[APP_SECRET_HASH_ENV]
    return True


class AppUser(AnonymousUser):
    """Whoever uses the desktop app. It is not an account and is never saved."""

    id = pk = 0
    username = "Nadir app"
    is_staff = True
    # Not an account: refused wherever Django asks for an active one.
    is_active = False
    is_desktop_app = True

    @property
    def is_anonymous(self) -> bool:
        return False

    @property
    def is_authenticated(self) -> bool:
        return True

    def get_session_auth_hash(self) -> str:
        """Django ends a session whose hash differs: one made with a former secret."""
        return salted_hmac("orchestrator.app_access", _fingerprint(), algorithm="sha256").hexdigest()

    def get_session_auth_fallback_hash(self) -> tuple[str, ...]:
        return ()


class AppBackend(BaseBackend):
    """Reads the sessions opened by the app. It accepts no username or password."""

    def get_user(self, user_id: int) -> AppUser | None:
        return AppUser() if is_enabled() else None


def is_from_this_mac(request: HttpRequest) -> bool:
    try:
        return ipaddress.ip_address(request.META.get("REMOTE_ADDR", "")).is_loopback
    except ValueError:
        return False


def has_app_secret(request: HttpRequest) -> bool:
    scheme, _, secret = request.headers.get("Authorization", "").partition(" ")
    received = hashlib.sha256(secret.encode()).hexdigest()
    return scheme == "Bearer" and is_enabled() and hmac.compare_digest(received, _fingerprint())


def create_link_token() -> str:
    token = secrets.token_urlsafe(32)
    now = time.monotonic()
    with _links_lock:
        for expired in [key for key, expiry in _links.items() if expiry <= now]:
            del _links[expired]
        _links[token] = now + LINK_SECONDS
    return token


def use_link_token(token: str) -> bool:
    """True once, and only before the link expires."""
    with _links_lock:
        expiry = _links.pop(token, 0.0)
    return time.monotonic() < expiry


def open_session(request: HttpRequest) -> None:
    """Sign the app in. Django's login() would record the visit on a saved account."""
    request.session.flush()
    request.session[SESSION_KEY] = str(AppUser.pk)
    request.session[BACKEND_SESSION_KEY] = _BACKEND_PATH
    request.session[HASH_SESSION_KEY] = AppUser().get_session_auth_hash()
