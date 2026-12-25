"""Settings page, API keys in the Keychain, and restart (MLX-152)."""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from django.conf import settings
from django.urls import reverse

from mlx_orchestrator import user_settings
from orchestrator import app_settings, secret_store, serve_supervisor
from orchestrator.gateway.auth import verify_gateway_api_key
from orchestrator.gateway.config import assert_gateway_bind_safe
from orchestrator.gateway.router import GatewayRouteError
from orchestrator.mcp.auth_middleware import configured_mcp_api_key

pytestmark = [pytest.mark.ticket("MLX-152")]

KEY = secret_store.GATEWAY_KEY_NAME


class FakeKeychain:
    """Stands in for /usr/bin/security; ``locked`` makes it refuse everything."""

    def __init__(self) -> None:
        self.items: dict[str, str] = {}
        self.locked = False
        self.calls: list[list[str]] = []

    def run(self, arguments: list[str], *, stdin: str | None = None) -> str:
        self.calls.append(arguments)
        if self.locked:
            raise secret_store.SecretStoreError("locked")
        if stdin is not None:
            match = re.search(r'-a "([^"]+)" -X ([0-9a-f]+)', stdin)
            assert match
            self.items[match[1]] = bytes.fromhex(match[2]).decode()
            return ""
        account = arguments[arguments.index("-a") + 1]
        if account not in self.items:
            raise secret_store.SecretStoreError("missing")
        if arguments[0] == "delete-generic-password":
            del self.items[account]
            return ""
        return self.items[account]


@pytest.fixture(autouse=True)
def settings_path(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "settings.json"
    monkeypatch.setenv(user_settings.SETTINGS_FILE_ENV, str(path))
    for key in (*user_settings.MANAGED_KEYS, KEY, secret_store.MCP_KEY_NAME, user_settings.APPLIED_ENV):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(secret_store, "_cache", {})
    monkeypatch.setattr(secret_store, "_stored_accounts", {})
    monkeypatch.setattr(serve_supervisor, "port_in_use", lambda host, port: False)
    return path


@pytest.fixture
def keychain(monkeypatch) -> FakeKeychain:
    fake = FakeKeychain()
    monkeypatch.setattr(secret_store, "_run_security", fake.run)
    monkeypatch.setattr(secret_store, "keychain_available", lambda: True)
    return fake


@pytest.fixture
def admin(client, django_user_model):
    client.force_login(django_user_model.objects.create_user("admin", is_staff=True))
    return client


def form(**changes: str) -> dict[str, str]:
    """The form as the browser sends it, with some values changed."""
    data = {}
    for section in ("access", "memory", "advanced"):
        for row in app_settings.form_fields(section):
            if row["field"].kind != "switch" or row["checked"]:
                data[row["field"].key] = row["value"]
    return {**data, **changes}


def saved(path: Path) -> dict:
    return json.loads(path.read_text())["values"]


def _accepts(key: str | None) -> bool:
    try:
        verify_gateway_api_key(authorization=f"Bearer {key}" if key else None, x_api_key=None)
    except GatewayRouteError as exc:
        assert exc.status_code == 401
        return False
    return True


def _load_settings(env: dict[str, str]) -> dict[str, str]:
    """Load the real settings module in a new process and return some values."""
    code = (
        "import json, os; from django.conf import settings as s;"
        "print(json.dumps({'port': s.NADIR_GATEWAY_PORT, 'reserve': s.NADIR_MEMORY_RESERVE_GB,"
        "'applied': os.environ.get('NADIR_APPLIED_USER_SETTINGS', '')}))"
    )
    # Empty values stand for the developer's .env, which must not decide the result.
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("NADIR_", "DJANGO_", "PYTEST"))}
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=settings.BASE_DIR, capture_output=True, text=True, timeout=60, check=False,
        env={**clean, "DJANGO_SETTINGS_MODULE": "mlx_orchestrator.settings", "DJANGO_SECRET_KEY": "test-only", **env},
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


# --- Storage and priority


@pytest.mark.ac("MLX-152:AC1")
def test_missing_or_damaged_file_changes_nothing(settings_path) -> None:
    env: dict[str, str] = {}
    user_settings.apply_settings_file(env)
    settings_path.write_text("{ not json")
    user_settings.apply_settings_file(env)
    assert env == {}


@pytest.mark.ac("MLX-152:AC2")
@pytest.mark.ac("MLX-152:AC3")
def test_django_uses_the_file_below_the_environment(settings_path) -> None:
    user_settings.write_settings_file(
        {"values": {"NADIR_GATEWAY_PORT": "12380", "NADIR_MEMORY_RESERVE_GB": "7.5"}}
    )
    loaded = _load_settings({"NADIR_SETTINGS_FILE": str(settings_path), "NADIR_GATEWAY_PORT": "13380"})
    assert loaded["port"] == 13380
    assert float(loaded["reserve"]) == 7.5
    assert "NADIR_GATEWAY_PORT" not in loaded["applied"]


@pytest.mark.ac("MLX-152:AC4")
def test_a_restarted_child_takes_the_new_value(settings_path) -> None:
    """The environment of the parent holds the former value: it must not win."""
    user_settings.write_settings_file({"values": {"NADIR_GATEWAY_PORT": "12380"}})
    env: dict[str, str] = {}
    user_settings.apply_settings_file(env)
    user_settings.write_settings_file({"values": {"NADIR_GATEWAY_PORT": "12381"}})
    user_settings.forget_applied_settings(env)
    user_settings.apply_settings_file(env)
    assert env["NADIR_GATEWAY_PORT"] == "12381"


@pytest.mark.ac("MLX-152:AC8")
def test_values_from_the_environment_stay_as_they_are() -> None:
    env = {"NADIR_GATEWAY_HOST": "0.0.0.0", "NADIR_GATEWAY_API_KEY": "from-env"}
    before = dict(env)
    user_settings.write_settings_file({"values": {"NADIR_GATEWAY_HOST": "127.0.0.1"}})
    user_settings.forget_applied_settings(env)
    user_settings.apply_settings_file(env)
    assert env == before


@pytest.mark.ac("MLX-152:AC7")
def test_settings_file_is_private(settings_path) -> None:
    user_settings.write_settings_file({"values": {}})
    assert settings_path.stat().st_mode & 0o777 == 0o600


# --- API keys


@pytest.mark.ac("MLX-152:AC5")
def test_new_key_applies_at_once_and_the_former_is_refused(keychain) -> None:
    assert _accepts(None)
    first = secret_store.replace_secret(KEY)
    assert _accepts(first) and not _accepts(None)
    second = secret_store.replace_secret(KEY)
    assert _accepts(second) and not _accepts(first)
    assert list(keychain.items.values()) == [second]


@pytest.mark.ac("MLX-152:AC5")
def test_another_process_sees_the_new_key(keychain, settings_path) -> None:
    first = secret_store.replace_secret(KEY)
    assert _accepts(first)
    # What the interface process does, without touching the memory of this one.
    keychain.items["other"] = "new-key"
    user_settings.write_settings_file({"values": {}, "secrets": {KEY: "other"}})
    assert _accepts("new-key") and not _accepts(first)


@pytest.mark.ac("MLX-152:AC5")
def test_keychain_is_read_once_per_key(keychain) -> None:
    key = secret_store.replace_secret(KEY)
    keychain.calls.clear()
    assert all(_accepts(key) for _ in range(5))
    assert len(keychain.calls) == 1


@pytest.mark.ac("MLX-152:AC6")
def test_unreadable_key_closes_access(keychain) -> None:
    secret_store.replace_secret(KEY)
    keychain.locked = True
    assert not _accepts(None)
    assert not _accepts("")
    assert configured_mcp_api_key()


@pytest.mark.ac("MLX-152:AC6")
def test_gateway_open_to_the_network_needs_a_key(keychain, monkeypatch) -> None:
    with pytest.raises(SystemExit):
        assert_gateway_bind_safe("0.0.0.0")
    key = secret_store.replace_secret(KEY)
    assert_gateway_bind_safe("0.0.0.0")
    monkeypatch.setenv("NADIR_GATEWAY_HOST", "0.0.0.0")
    secret_store.remove_secret(KEY)
    assert not _accepts(None) and not _accepts(key)


@pytest.mark.ac("MLX-152:AC7")
def test_key_is_not_in_arguments_file_or_logs(keychain, settings_path, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    key = secret_store.replace_secret(KEY)
    keychain.locked = True
    secret_store._cache.clear()
    secret_store.secret_value(KEY)
    secret_store.remove_secret(KEY)
    assert caplog.records
    everything = f"{keychain.calls}{settings_path.read_text()}{caplog.text}"
    assert key not in everything and key.encode().hex() not in everything


# --- Page


@pytest.mark.ac("MLX-152:AC2")
@pytest.mark.django_db
def test_page_saves_and_shows_the_values(admin, settings_path) -> None:
    response = admin.post(reverse("settings"), form(
        NADIR_MEMORY_RESERVE_GB="6.5", IMAGE_OUTPUT_TTL_SECONDS="30", NADIR_SERVE_WITH_MCP="true",
    ))
    assert response.status_code == 302
    assert saved(settings_path) == {
        "NADIR_MEMORY_RESERVE_GB": "6.5", "IMAGE_OUTPUT_TTL_SECONDS": "1800", "NADIR_SERVE_WITH_MCP": "true",
    }
    page = admin.get(reverse("settings")).content.decode()
    assert 'value="6.5"' in page and 'value="30"' in page
    assert "Restart Nadir to apply your changes." in page


@pytest.mark.ac("MLX-152:AC2")
@pytest.mark.django_db
def test_switch_can_be_turned_off(admin, settings_path) -> None:
    data = form()
    del data["NADIR_IDLE_OFFLOAD_ENABLED"]
    admin.post(reverse("settings"), data)
    assert saved(settings_path) == {"NADIR_IDLE_OFFLOAD_ENABLED": "false"}


@pytest.mark.ac("MLX-152:AC2")
@pytest.mark.parametrize(("key", "value", "message"), [
    ("NADIR_MEMORY_RESERVE_GB", "lots", "Enter a number."),
    ("NADIR_MEMORY_RESERVE_GB", "NaN", "Enter a number."),
    ("NADIR_MEMORY_RESERVE_GB", "-1", "between 0 and 512"),
    ("NADIR_GATEWAY_MAX_CONCURRENT_GLOBAL", "2.5", "whole number"),
    ("NADIR_GATEWAY_PORT", "80", "between 1024 and 65535"),
    ("NADIR_GATEWAY_PORT", "11450", "kept for the models"),
    ("NADIR_GATEWAY_PORT", "8000", "Already used by"),
    ("NADIR_GATEWAY_HOST", "10.0.0.1", "Choose one of the options."),
    ("NADIR_GATEWAY_ALLOWED_HOSTS", "http://mac:80", "Leave out http://"),
])
@pytest.mark.django_db
def test_wrong_value_is_explained_and_nothing_is_saved(admin, settings_path, key, value, message) -> None:
    response = admin.post(reverse("settings"), form(**{key: value}))
    assert response.status_code == 400
    assert message in response.content.decode()
    assert not settings_path.exists()


@pytest.mark.ac("MLX-152:AC2")
def test_port_of_another_program_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(serve_supervisor, "port_in_use", lambda host, port: port == 9999)
    assert "Another program" in app_settings.save_settings(form(DJANGO_HTTP_PORT="9999"))["DJANGO_HTTP_PORT"]


@pytest.mark.ac("MLX-152:AC3")
@pytest.mark.django_db
def test_value_from_the_environment_is_locked(admin, settings_path, monkeypatch) -> None:
    monkeypatch.setenv("NADIR_MEMORY_RESERVE_GB", "9")
    page = admin.get(reverse("settings")).content.decode()
    assert "Set by an environment variable. Change it there." in page
    admin.post(reverse("settings"), form(NADIR_MEMORY_RESERVE_GB="2"))
    assert saved(settings_path) == {}


@pytest.mark.ac("MLX-152:AC3")
def test_origin_names_the_env_file(tmp_path, monkeypatch) -> None:
    (tmp_path / ".env").write_text("NADIR_MCP_PORT=12000\n")
    monkeypatch.setenv("NADIR_MCP_PORT", "12000")
    with patch.object(app_settings.settings, "NADIR_HOME", tmp_path):
        assert app_settings.locked_by("NADIR_MCP_PORT") == "the .env file"


@pytest.mark.ac("MLX-152:AC6")
@pytest.mark.django_db
def test_network_access_needs_a_key_and_an_address(admin, keychain, settings_path) -> None:
    network = {"NADIR_GATEWAY_HOST": app_settings.NETWORK_HOST}
    errors = app_settings.save_settings(form(**network))
    assert set(errors) == {"NADIR_GATEWAY_HOST", "NADIR_GATEWAY_ALLOWED_HOSTS"}
    admin.post(reverse("settings_key_generate", args=["gateway"]))
    assert app_settings.save_settings(form(**network, NADIR_GATEWAY_ALLOWED_HOSTS="mac.local")) == {}
    # The key cannot go while the gateway is open, or will be after a restart.
    admin.post(reverse("settings_key_remove", args=["gateway"]))
    assert secret_store.is_configured(KEY)


@pytest.mark.ac("MLX-152:AC7")
@pytest.mark.django_db
def test_key_is_masked_until_asked(admin, keychain) -> None:
    admin.post(reverse("settings_key_generate", args=["gateway"]))
    key = secret_store.secret_value(KEY)
    assert key not in admin.get(reverse("settings")).content.decode()
    url = reverse("settings_key_reveal", args=["gateway"])
    assert admin.get(url).status_code == 405
    response = admin.post(url)
    assert response.json() == {"key": key}
    assert "no-store" in response["Cache-Control"]


@pytest.mark.ac("MLX-152:AC7")
@pytest.mark.django_db
def test_page_is_for_administrators(client, django_user_model) -> None:
    urls = [reverse("settings"), reverse("settings_restart")] + [
        reverse(f"settings_key_{action}", args=["gateway"]) for action in ("generate", "remove", "reveal")
    ]
    assert all(client.post(url).status_code == 302 for url in urls)
    client.force_login(django_user_model.objects.create_user("someone"))
    assert all(client.post(url).status_code == 403 for url in urls)


@pytest.mark.ac("MLX-152:AC3")
@pytest.mark.django_db
def test_key_set_in_the_environment_cannot_be_replaced(admin, keychain, monkeypatch) -> None:
    monkeypatch.setenv(KEY, "from-env")
    admin.post(reverse("settings_key_generate", args=["gateway"]))
    admin.post(reverse("settings_key_remove", args=["gateway"]))
    assert keychain.items == {} and _accepts("from-env")


@pytest.mark.ac("MLX-152:AC8")
@pytest.mark.django_db
def test_without_a_keychain_the_page_points_to_the_env_file(admin, monkeypatch) -> None:
    monkeypatch.setattr(secret_store, "keychain_available", lambda: False)
    assert "On this system, set the key in the .env file." in admin.get(reverse("settings")).content.decode()
    admin.post(reverse("settings_key_generate", args=["gateway"]))
    assert not secret_store.is_configured(KEY)


# --- Restart


@pytest.mark.ac("MLX-152:AC4")
@pytest.mark.django_db
def test_restart_is_offered_only_under_serve(admin, monkeypatch) -> None:
    assert admin.post(reverse("settings_restart")).status_code == 409
    monkeypatch.setenv(serve_supervisor.SERVE_PARENT_PID_ENV, str(os.getppid()))
    app_settings.save_settings(form(DJANGO_HTTP_PORT="8123"))
    assert "Restart Now" in admin.get(reverse("settings")).content.decode()
    with patch("orchestrator.settings_views.threading.Timer") as timer:
        assert admin.post(reverse("settings_restart")).json() == {"port": 8123}
    timer.return_value.start.assert_called_once()
    with patch("orchestrator.serve_supervisor.os.kill") as kill:
        assert serve_supervisor.request_stack_restart()
    kill.assert_called_once_with(os.getppid(), signal.SIGUSR1)


@pytest.mark.ac("MLX-152:AC4")
def test_serve_restarts_itself_after_stopping_its_children() -> None:
    from django.core.management import call_command

    from orchestrator.log_limit import LogLimiter
    from orchestrator.macs.server import LinkKeeper

    serve = "orchestrator.management.commands.serve"
    handlers: dict[int, object] = {}
    order: list[str] = []

    def wait(_processes, *, should_stop, on_turn):
        assert [type(call) for call in on_turn] == [LogLimiter, LinkKeeper]
        handlers[signal.SIGUSR1](signal.SIGUSR1, None)
        assert should_stop()

    class Replaced(Exception):
        """exec never returns."""

    def execv(*_args) -> None:
        order.append("exec")
        raise Replaced

    with (
        patch(f"{serve}.reclaim_stale_serve_ports", return_value=[]),
        patch(f"{serve}.assert_serve_ports_free"),
        patch(f"{serve}.enable_sqlite_wal"),
        patch(f"{serve}.start_children", return_value=[]),
        patch(f"{serve}.stop_children", side_effect=lambda *a, **k: order.append("stop")),
        patch(f"{serve}.wait_for_exit", side_effect=wait),
        patch(f"{serve}.signal.signal", side_effect=handlers.__setitem__),
        patch(f"{serve}.os.execv", side_effect=execv),
        pytest.raises(Replaced),
    ):
        call_command("serve", skip_migrate=True, skip_collectstatic=True)
    assert order[:2] == ["stop", "exec"]


@pytest.mark.ac("MLX-152:AC4")
def test_stop_finds_nadir_after_a_port_change() -> None:
    """The saved ports are not those in use before a restart."""
    spec = serve_supervisor.default_serve_spec()
    serve_supervisor.record_running_stack(spec)
    with (
        patch.object(serve_supervisor, "_listener_pids", return_value=[]),
        patch.object(serve_supervisor, "_is_project_stack_process", return_value=True),
    ):
        assert serve_supervisor.find_stack_pids(spec)[0] == {os.getpid()}
        serve_supervisor.forget_running_stack()
        assert serve_supervisor.find_stack_pids(spec)[0] == set()
