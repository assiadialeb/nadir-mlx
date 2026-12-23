"""A Hugging Face key for the models that ask for an account (MLX-141)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import httpx2
import pytest
import requests
from django.contrib.messages import get_messages
from django.urls import reverse
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

from mlx_orchestrator import user_settings
from orchestrator import app_settings, downloader, huggingface_client, secret_store, whisper_assets
from orchestrator.discover_page import _note
from orchestrator.models import ModelDownload

pytestmark = [pytest.mark.ticket("MLX-141"), pytest.mark.django_db]

NAME = secret_store.HUGGING_FACE_KEY_NAME
KEY = "hf_" + "example" * 4
REPO = "maker/Closed-4bit"


@pytest.fixture(autouse=True)
def settings_path(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "settings.json"
    monkeypatch.setenv(user_settings.SETTINGS_FILE_ENV, str(path))
    for name in (NAME, "HF_XET_HIGH_PERFORMANCE", user_settings.APPLIED_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(secret_store, "_cache", {})
    monkeypatch.setattr(secret_store, "_stored_accounts", {})
    return path


@pytest.fixture(autouse=True)
def keychain(monkeypatch) -> dict[str, str]:
    items: dict[str, str] = {}

    def run(arguments, *, stdin=None) -> str:
        if stdin is not None:
            account, value = re.search(r'-a "([^"]+)" -X ([0-9a-f]+)', stdin).groups()
            items[account] = bytes.fromhex(value).decode()
            return ""
        account = arguments[arguments.index("-a") + 1]
        return items.pop(account) if arguments[0].startswith("delete") else items[account]

    monkeypatch.setattr(secret_store, "_run_security", run)
    monkeypatch.setattr(secret_store, "keychain_available", lambda: True)
    return items


@pytest.fixture
def hub(monkeypatch):
    """Hugging Face, as ``requests`` sees it."""

    class Hub:
        status = 200
        asked: list[tuple[str, dict]] = []

        def get(self, url, **options):
            self.asked.append((url, options.get("headers") or {}))
            if self.status is None:
                raise requests.ConnectionError("offline")
            answer = requests.Response()
            answer.status_code = self.status
            return answer

    fake = Hub()
    fake.asked = []
    monkeypatch.setattr(huggingface_client.requests, "get", fake.get)
    return fake


@pytest.fixture
def admin(client, django_user_model):
    client.force_login(django_user_model.objects.create_user("admin", is_staff=True))
    return client


def _refusal(kind, status: int):
    answer = httpx2.Response(status, request=httpx2.Request("GET", f"https://huggingface.co/{REPO}"))
    return kind("Client Error. (Request ID: 1)", response=answer)


def _download(monkeypatch, tmp_path, settings, *, needs_key: bool, repo: str = REPO) -> tuple[ModelDownload, list]:
    """Run a download against a repository that may ask for the key."""
    settings.MODELS_DIR = tmp_path
    keys: list = []

    def snapshot(**options) -> None:
        keys.append(options["token"])
        if needs_key and options["token"] != KEY:
            raise _refusal(GatedRepoError, 401)
        Path(options["local_dir"]).mkdir()

    monkeypatch.setattr(downloader, "assert_available", lambda: None)
    monkeypatch.setattr(downloader, "snapshot_download", snapshot)
    monkeypatch.setattr(downloader, "is_model_complete", lambda path: Path(path).is_dir())
    monkeypatch.setattr(downloader, "start_if_first", lambda name: None)
    record = ModelDownload.objects.create(repo_id=repo, local_path=str(tmp_path / "model"), status="DOWNLOADING")
    downloader._download_thread(repo, record.pk)
    record.refresh_from_db()
    return record, keys


@pytest.mark.ac("MLX-141:AC1")
def test_the_key_opens_a_model_that_asks_for_an_account(monkeypatch, tmp_path, settings) -> None:
    secret_store.store_secret(NAME, KEY)
    record, keys = _download(monkeypatch, tmp_path, settings, needs_key=True)
    assert (record.status, record.error_message) == ("COMPLETED", "")
    assert keys == [KEY]


@pytest.mark.ac("MLX-141:AC1")
def test_without_the_key_the_page_tells_what_to_do(monkeypatch, tmp_path, settings) -> None:
    record, _keys = _download(monkeypatch, tmp_path, settings, needs_key=True)
    assert record.status == "FAILED"
    assert record.error_message == (
        f"This model needs your agreement: accept its conditions on huggingface.co/{REPO}, "
        "then add your Hugging Face key in Settings."
    )


@pytest.mark.ac("MLX-141:AC1")
def test_discover_invites_to_read_the_reason() -> None:
    assert _note({"download_status": "FAILED"}) == ("Download stopped: see why", True)


@pytest.mark.ac("MLX-141:AC1")
def test_each_refusal_has_its_explanation() -> None:
    missing = _refusal(RepositoryNotFoundError, 404)
    assert "If it is private, add your Hugging Face key" in huggingface_client.download_error(missing, REPO)
    secret_store.store_secret(NAME, KEY)
    assert "your key does not give access" in huggingface_client.download_error(missing, REPO)
    closed = _refusal(GatedRepoError, 403)
    assert "with the account of your key" in huggingface_client.download_error(closed, REPO)
    assert huggingface_client.download_error(OSError("No space left"), REPO) == "No space left"


@pytest.mark.ac("MLX-141:AC2")
def test_public_models_need_no_key(monkeypatch, tmp_path, settings, hub) -> None:
    record, keys = _download(monkeypatch, tmp_path, settings, needs_key=False, repo="mlx-community/Open-4bit")
    assert record.status == "COMPLETED"
    assert keys == [None]
    huggingface_client.huggingface_get("https://huggingface.co/api/models")
    assert hub.asked == [("https://huggingface.co/api/models", {})]


def test_the_search_uses_the_key_and_only_at_hugging_face(hub) -> None:
    secret_store.store_secret(NAME, KEY)
    huggingface_client.huggingface_get("https://huggingface.co/api/models", params={"limit": 1})
    assert hub.asked[0][1] == {"Authorization": f"Bearer {KEY}"}
    with pytest.raises(ValueError, match=r"huggingface\.co"):
        huggingface_client.huggingface_get("https://example.com/api/models")
    assert len(hub.asked) == 1


def test_the_files_of_whisper_use_the_key(monkeypatch, tmp_path) -> None:
    secret_store.store_secret(NAME, KEY)
    keys = []

    def fetch(_repo, filename, *, local_dir, token) -> None:
        keys.append(token)
        (Path(local_dir) / filename).write_text("{}")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fetch)
    folder = tmp_path / "whisper-large-v3-mlx"
    folder.mkdir()
    whisper_assets.ensure_whisper_hf_assets(folder)
    assert set(keys) == {KEY}


@pytest.mark.ac("MLX-141:AC3")
def test_the_key_is_kept_in_the_keychain_and_never_shown(admin, hub, keychain, settings_path) -> None:
    page = admin.get(reverse("settings")).content.decode()
    assert "Not set" in page
    answer = admin.post(reverse("settings_hf_save"), {"key": f" {KEY} "}, follow=True)
    assert "Hugging Face key saved." in answer.content.decode()
    assert list(keychain.values()) == [KEY]
    assert KEY not in settings_path.read_text()
    assert KEY not in answer.content.decode()
    assert KEY not in admin.get(reverse("settings")).content.decode()
    for slug in ("huggingface", "hugging-face", NAME):
        assert admin.post(reverse("settings_key_reveal", args=[slug])).status_code == 404
    admin.post(reverse("settings_hf_remove"))
    assert keychain == {}
    assert huggingface_client.huggingface_key() is None


@pytest.mark.ac("MLX-141:AC3")
@pytest.mark.parametrize(("key", "status", "message"), [
    ("not-a-key", 200, "starts with hf_"),
    ("hf_two words here", 200, "starts with hf_"),
    ("", 200, "starts with hf_"),
    (KEY, 401, "refuses this key"),
])
def test_a_wrong_key_is_not_saved(admin, hub, keychain, key, status, message) -> None:
    hub.status = status
    answer = admin.post(reverse("settings_hf_save"), {"key": key})
    assert message in str(next(iter(get_messages(answer.wsgi_request))))
    assert keychain == {}


@pytest.mark.parametrize("status", [None, 429, 503])
def test_a_key_is_saved_when_hugging_face_cannot_check_it(hub, status) -> None:
    hub.status = status
    huggingface_client.save_huggingface_key(KEY)
    assert huggingface_client.huggingface_key() == KEY


@pytest.mark.ac("MLX-141:AC3")
def test_only_an_administrator_changes_the_key(client, django_user_model, keychain) -> None:
    client.force_login(django_user_model.objects.create_user("reader"))
    for name in ("settings_hf_save", "settings_hf_remove"):
        assert client.post(reverse(name), {"key": KEY}).status_code == 403
    assert keychain == {}


@pytest.mark.ac("MLX-141:AC5")
def test_the_environment_wins_and_locks_the_page(admin, monkeypatch, keychain) -> None:
    secret_store.store_secret(NAME, KEY)
    monkeypatch.setenv(NAME, "hf_from_the_environment")
    assert huggingface_client.huggingface_key() == "hf_from_the_environment"
    page = admin.get(reverse("settings")).content.decode()
    assert "Set by an environment variable" in page
    assert "hf_from_the_environment" not in page
    for name in ("settings_hf_save", "settings_hf_remove"):
        answer = admin.post(reverse(name), {"key": KEY})
        assert "change it where it is set" in str(next(iter(get_messages(answer.wsgi_request))))
    assert list(keychain.values()) == [KEY]


def test_without_a_keychain_the_page_points_to_the_env_file(admin, monkeypatch, keychain) -> None:
    monkeypatch.setattr(secret_store, "keychain_available", lambda: False)
    assert "set HF_TOKEN in the .env file" in admin.get(reverse("settings")).content.decode()
    admin.post(reverse("settings_hf_save"), {"key": KEY})
    assert keychain == {}


@pytest.mark.ac("MLX-141:AC4")
def test_fastest_downloads_reach_the_library_after_a_restart(admin, settings_path) -> None:
    values = {
        row["field"].key: row["value"]
        for section in ("access", "memory", "advanced")
        for row in app_settings.form_fields(section)
        if row["field"].kind != "switch"
    }
    assert app_settings.save_settings({**values, "HF_XET_HIGH_PERFORMANCE": "true"}) == {}
    assert json.loads(settings_path.read_text())["values"]["HF_XET_HIGH_PERFORMANCE"] == "true"
    environment: dict[str, str] = {}
    user_settings.apply_settings_file(environment)
    assert environment["HF_XET_HIGH_PERFORMANCE"] == "true"
    assert "HF_XET_HIGH_PERFORMANCE" not in os.environ


@pytest.mark.ac("MLX-141:AC5")
def test_the_example_file_explains_both_values(settings) -> None:
    example = (Path(settings.BASE_DIR) / ".env.example").read_text()
    assert "# HF_TOKEN=" in example
    assert "# HF_XET_HIGH_PERFORMANCE=" in example
