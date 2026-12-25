"""API keys in the macOS Keychain, usable from the UI, the gateway and MCP.

``data/settings.json`` only records that a key exists, with a version that changes at
each replacement. The other processes notice it and read the Keychain again, so a new
key applies to the next request.
"""

from __future__ import annotations

import logging
import math
import os
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

from mlx_orchestrator.user_settings import (
    SETTINGS_LOCK,
    read_settings_file,
    settings_file,
    write_settings_file,
)

logger = logging.getLogger(__name__)

GATEWAY_KEY_NAME = "NADIR_GATEWAY_API_KEY"
MCP_KEY_NAME = "NADIR_MCP_API_KEY"
# The name that the Hugging Face library also reads in the environment.
HUGGING_FACE_KEY_NAME = "HF_TOKEN"
# It opens the private key of this Mac for the others (MLX-225).
LINK_KEY_NAME = "NADIR_LINK_KEY"

_SECURITY = "/usr/bin/security"
_SERVICE = "Nadir MLX"
# What the Keychain takes in one line. A longer secret is in several parts.
_LONGEST_PART = 1500
_RETRY_SECONDS = 5.0
_UNREADABLE = secrets.token_urlsafe(32)


class SecretStoreError(RuntimeError):
    """The Keychain refused an operation."""


def keychain_available() -> bool:
    return sys.platform == "darwin" and os.path.exists(_SECURITY)


def _run_security(arguments: list[str], *, stdin: str | None = None) -> str:
    try:
        result = subprocess.run(
            [_SECURITY, *arguments],
            input=stdin, capture_output=True, text=True, check=False, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SecretStoreError("The macOS Keychain does not answer.") from exc
    # ``security -i`` ends with 0 even when its command failed.
    if result.returncode != 0 or (stdin is not None and result.stderr.strip()):
        raise SecretStoreError("The macOS Keychain refused the operation. Is it unlocked?")
    return result.stdout.rstrip("\n")


def _parts(account: str) -> list[str]:
    """The entries of a secret: "name:id", or "name:id:3" when it is in three parts."""
    count = account.split(":")[2:]
    return [f"{account}:{number}" for number in range(int(count[0]))] if count else [account]


def _keychain_write(account: str, value: str) -> None:
    for number, part in enumerate(_parts(account)):
        text = value[number * _LONGEST_PART:(number + 1) * _LONGEST_PART] if part != account else value
        # Through stdin: arguments are visible to every program of the Mac.
        command = f'add-generic-password -U -s "{_SERVICE}" -a "{part}" -X {text.encode().hex()}\n'
        _run_security(["-i"], stdin=command)


def _keychain_read(account: str) -> str:
    return "".join(_run_security(["find-generic-password", "-s", _SERVICE, "-a", part, "-w"]) for part in _parts(account))


def _keychain_delete(account: str) -> None:
    for part in _parts(account):
        _run_security(["delete-generic-password", "-s", _SERVICE, "-a", part])


@dataclass
class _Cached:
    account: str
    value: str
    read_at: float


_cache: dict[str, _Cached] = {}
# By settings file: its modification stamp, and the keys it records.
_stored_accounts: dict[str, tuple[tuple[int, int], dict[str, str]]] = {}
_lock = threading.Lock()


def _accounts() -> dict[str, str]:
    """Recorded keys, read again only when the settings file changes."""
    path = settings_file()
    try:
        info = path.stat()
        stamp = (info.st_mtime_ns, info.st_ino)
    except OSError:
        return {}
    stored = _stored_accounts.get(str(path))
    if stored is None or stored[0] != stamp:
        stored = (stamp, read_settings_file(path)["secrets"])
        _stored_accounts[str(path)] = stored
    return stored[1]


def environment_value(name: str) -> str:
    return os.environ.get(name, "").strip()


def is_configured(name: str) -> bool:
    """True when a key is set, even if the Keychain cannot be read right now."""
    return bool(environment_value(name) or _accounts().get(name))


def secret_value(name: str) -> str:
    """The key, from the environment first; empty when not set or not readable."""
    from_environment = environment_value(name)
    if from_environment:
        return from_environment
    with _lock:
        account = _accounts().get(name)
        if not account:
            return ""
        cached = _cache.get(name)
        if cached and cached.account == account:
            if cached.value or time.monotonic() - cached.read_at < _RETRY_SECONDS:
                return cached.value
        try:
            value = _keychain_read(account)
        except SecretStoreError as exc:
            logger.warning("An API key cannot be read, requests that need it are refused: %s", exc)
            value = ""
        _cache[name] = _Cached(account, value, time.monotonic())
        return value


def expected_key(name: str) -> str:
    """The key a client must send. Empty only when no key is configured.

    A key that exists but cannot be read gives a value nobody knows: access stays
    closed instead of becoming free.
    """
    if not is_configured(name):
        return ""
    return secret_value(name) or _UNREADABLE


def replace_secret(name: str) -> str:
    """Create a new key, store it, and forget the former one."""
    value = f"nadir-{secrets.token_urlsafe(32)}"
    store_secret(name, value)
    return value


def store_secret(name: str, value: str) -> None:
    """Store a key that comes from elsewhere, and forget the former one."""
    account = f"{name}:{secrets.token_hex(8)}"
    if len(value) > _LONGEST_PART:
        account += f":{math.ceil(len(value) / _LONGEST_PART)}"
    _keychain_write(account, value)
    if _keychain_read(account) != value:
        raise SecretStoreError("The macOS Keychain did not keep the new key.")
    _record(name, account)


def remove_secret(name: str) -> None:
    _record(name, None)


def _record(name: str, account: str | None) -> None:
    with SETTINGS_LOCK:
        data = read_settings_file()
        former = data["secrets"].pop(name, None)
        if account:
            data["secrets"][name] = account
        write_settings_file(data)
    if former:
        try:
            _keychain_delete(former)
        except SecretStoreError as exc:
            logger.warning("A former key stays in the Keychain, but is no longer accepted: %s", exc)
