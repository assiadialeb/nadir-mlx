"""Requests to Hugging Face: the key of the user, the search, and the errors in plain words."""

from __future__ import annotations

import re
from typing import Any

import requests

from orchestrator import secret_store
from orchestrator.security_utils import validate_huggingface_api_url

_WHO_AM_I = "https://huggingface.co/api/whoami-v2"
_KEY = re.compile(r"hf_[A-Za-z0-9_]{8,200}")


def huggingface_key() -> str | None:
    """The key of the user; None lets the library use its own sign-in, if any."""
    return secret_store.secret_value(secret_store.HUGGING_FACE_KEY_NAME) or None


def huggingface_get(url: str, **kwargs: Any) -> requests.Response:
    """GET huggingface.co only — SSRF guard for hub/registry callers."""
    key = huggingface_key()
    if key:
        kwargs["headers"] = {"Authorization": f"Bearer {key}", **(kwargs.get("headers") or {})}
    return requests.get(validate_huggingface_api_url(url), **kwargs)


def save_huggingface_key(key: str) -> None:
    """Keep a key that Hugging Face does not refuse. ValueError tells what to correct."""
    if not _KEY.fullmatch(key):
        raise ValueError("A Hugging Face key starts with hf_. Copy it again from your account.")
    try:
        answer = requests.get(_WHO_AM_I, headers={"Authorization": f"Bearer {key}"}, timeout=8)
        refused = answer.status_code == 401
    except requests.RequestException:
        refused = False  # Without a network, the first download tells.
    if refused:
        raise ValueError("Hugging Face refuses this key. Copy it again from your account.")
    secret_store.store_secret(secret_store.HUGGING_FACE_KEY_NAME, key)


def download_error(error: Exception, repo_id: str) -> str:
    """Why a download failed, with what to do when the model asks for an account."""
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    has_key = secret_store.is_configured(secret_store.HUGGING_FACE_KEY_NAME)
    if isinstance(error, GatedRepoError):
        accept = f"This model needs your agreement: accept its conditions on huggingface.co/{repo_id}"
        if has_key:
            return f"{accept}, with the account of your key. Then download it again."
        return f"{accept}, then add your Hugging Face key in Settings."
    if isinstance(error, RepositoryNotFoundError):
        if has_key:
            return "Hugging Face does not find this model, or your key does not give access to it."
        return "Hugging Face does not find this model. If it is private, add your Hugging Face key in Settings."
    return str(error)
