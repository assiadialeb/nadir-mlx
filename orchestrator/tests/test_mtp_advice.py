"""The advice about the fast generation, from the real use of a server (MLX-193)."""

from __future__ import annotations

from datetime import timedelta

import pytest
from django.contrib.auth import get_user_model
from django.contrib.messages import get_messages
from django.urls import reverse
from django.utils import timezone

from orchestrator import mtp_advice
from orchestrator.models import GatewayRequestMetric, InferenceInstance

pytestmark = [pytest.mark.ticket("MLX-193"), pytest.mark.django_db]

NAME = "NemoChonk-Nano-95B-A7B-Preview"
FAST = {"draft_kind": "mtp", "draft_model": NAME, "draft_block_size": 2}


@pytest.fixture(autouse=True)
def home(settings, tmp_path, monkeypatch):
    settings.NADIR_HOME = str(tmp_path)
    monkeypatch.setattr("orchestrator.perf_profiles.folder_includes_mtp", lambda name: "NemoChonk" in name)
    return tmp_path


@pytest.fixture
def changes(monkeypatch):
    """The options that the button saves, without starting a model."""
    saved: list[dict] = []
    monkeypatch.setattr(mtp_advice, "change_options", lambda instance, **values: saved.append(values))
    return saved


def _server(fast: bool, name: str = NAME, status: str = "STOPPED") -> InferenceInstance:
    advanced = {"enable_thinking": False, **(FAST if fast else {})}
    return InferenceInstance.objects.create(
        model_name=name, port=11440, status=status, launch_mode="MULTIMODAL",
        server_config={"model_id": "nemo", "protection": ["secrets"], "advanced": advanced},
    )


def _requests(server: InferenceInstance, count: int, together: int, *, days_ago: float = 1, **values) -> None:
    """Groups of requests of one second, that start at the same moment."""
    start = timezone.now() - timedelta(days=days_ago)
    fields = {"total_ms": 1000, "completion_tokens": 20, **values}
    GatewayRequestMetric.objects.bulk_create(
        GatewayRequestMetric(
            request_id=str(index), endpoint="/v1/chat/completions", instance=server,
            started_at=start + timedelta(seconds=10 * (index // together)), **fields,
        )
        for index in range(count)
    )


# AC2: how many requests at the same time


@pytest.mark.ac("MLX-193:AC2")
@pytest.mark.parametrize("together", [1, 2, 4])
def test_counts_the_requests_that_run_together(together):
    server = _server(fast=True)
    _requests(server, 60, together)
    use = mtp_advice.real_use(server)
    assert (use.requests, use.at_once, use.most) == (60, together, together)


@pytest.mark.ac("MLX-193:AC2")
def test_one_request_after_the_other_is_not_together():
    now = timezone.now()
    times = [(now, 1000), (now + timedelta(seconds=1), 1000)]
    assert mtp_advice._together(times) == (pytest.approx(1.0), 1)


@pytest.mark.ac("MLX-193:AC2")
def test_an_overlap_counts_for_its_length():
    now = timezone.now()
    at_once, most = mtp_advice._together([(now, 3000), (now + timedelta(seconds=2), 2000)])
    assert at_once == pytest.approx(5 / 4)
    assert most == 2


@pytest.mark.ac("MLX-193:AC2")
def test_leaves_out_old_failed_and_other_requests():
    server = _server(fast=True)
    _requests(server, 60, 4, days_ago=8)
    _requests(server, 60, 4, completion_tokens=None)
    _requests(_server(fast=True), 60, 4)
    assert mtp_advice.real_use(server) is None


@pytest.mark.ac("MLX-193:AC2")
@pytest.mark.parametrize(("days_ago", "is_shorter"), [(1, True), (6.5, False)])
def test_says_when_the_measures_cover_a_shorter_period(days_ago, is_shorter):
    server = _server(fast=True)
    _requests(server, 60, 4, days_ago=days_ago)
    assert mtp_advice.real_use(server).is_shorter is is_shorter


# AC3 and AC4: the advice


@pytest.mark.ac("MLX-193:AC3")
@pytest.mark.parametrize(("fast", "together", "turn"), [
    (True, 4, "off"), (True, 1, None), (False, 1, "on"), (False, 4, None),
])
def test_advises_only_when_the_setting_does_not_fit(fast, together, turn):
    server = _server(fast=fast)
    _requests(server, 60, together)
    advice = mtp_advice.advice_for(server)
    assert (advice and advice.turn) == turn


@pytest.mark.ac("MLX-193:AC1")
@pytest.mark.parametrize(("fast", "together", "turn"), [
    (True, 4, None), (True, 8, "off"), (False, 1, "on"), (False, 4, None),
])
def test_qwen4_stays_faster_with_four_requests(monkeypatch, fast, together, turn):
    monkeypatch.setattr("orchestrator.perf_profiles.folder_includes_mtp", lambda name: True)
    server = _server(fast=fast, name="Qwen3.8-Flash-Next-4bit-mtp")
    _requests(server, 64, together)
    advice = mtp_advice.advice_for(server)
    assert (advice and advice.turn) == turn


@pytest.mark.ac("MLX-193:AC4")
@pytest.mark.parametrize(("count", "is_shown"), [(49, False), (50, True)])
def test_needs_fifty_requests(count, is_shown):
    server = _server(fast=False)
    _requests(server, count, 1)
    assert bool(mtp_advice.advice_for(server)) is is_shown


@pytest.mark.ac("MLX-193:AC3")
def test_says_nothing_of_a_model_that_was_not_measured():
    server = _server(fast=False, name="Llama-3.2-3B")
    _requests(server, 60, 1)
    assert mtp_advice.advice_for(server) is None


@pytest.mark.ac("MLX-193:AC3")
def test_says_nothing_of_a_version_without_the_accelerator(monkeypatch):
    monkeypatch.setattr("orchestrator.perf_profiles.folder_includes_mtp", lambda name: False)
    server = _server(fast=False)
    _requests(server, 60, 1)
    assert mtp_advice.advice_for(server) is None


@pytest.fixture
def page(client, monkeypatch):
    client.force_login(get_user_model().objects.create_user("advice-user", is_staff=True))
    monkeypatch.setattr("orchestrator.views.list_installed_models", lambda: [])
    monkeypatch.setattr("orchestrator.views.refresh_instance_health", lambda instance: None)
    return client


def _choose(page, server: InferenceInstance, choice: str) -> str:
    response = page.post(reverse("fast_generation", args=[server.pk]), {"choice": choice})
    assert response.status_code == 302
    return str(next(iter(get_messages(response.wsgi_request))))


@pytest.mark.ac("MLX-193:AC3")
def test_the_page_says_that_the_change_restarts_the_model(page, changes):
    server = _server(fast=True, status="RUNNING")
    _requests(server, 60, 4)
    html = page.get(reverse("servers")).content.decode()
    assert "slows this model down" in html
    assert "The change restarts the model." in html
    assert "Turn Off and Restart" in html
    assert "Nadir keeps no older measure" in html
    assert changes == []


@pytest.mark.ac("MLX-193:AC3")
def test_turns_it_off_and_keeps_the_other_options(page, changes):
    server = _server(fast=True, status="RUNNING")
    _requests(server, 60, 4)
    assert "off" in _choose(page, server, "off")
    assert changes[0]["server_config"] == {
        "model_id": "nemo", "protection": ["secrets"], "advanced": {"enable_thinking": False},
    }
    assert changes[0]["restart"] is True


@pytest.mark.ac("MLX-193:AC3")
def test_turns_it_on_without_starting_a_stopped_model(page, changes):
    server = _server(fast=False)
    _requests(server, 60, 1)
    _choose(page, server, "on")
    assert changes[0]["server_config"]["advanced"] == {"enable_thinking": False, **FAST}
    assert changes[0]["restart"] is False


@pytest.mark.ac("MLX-193:AC3")
@pytest.mark.parametrize("choice", ["on", "", "anything"])
def test_refuses_a_choice_that_is_not_the_advice(page, changes, choice):
    server = _server(fast=True)
    _requests(server, 60, 4)
    assert "no longer up to date" in _choose(page, server, choice)
    assert changes == []


@pytest.mark.ac("MLX-193:AC4")
def test_hides_the_advice_for_this_server_only(page):
    server, other = _server(fast=True), _server(fast=True)
    for one in (server, other):
        _requests(one, 60, 4)
    assert "hidden" in _choose(page, server, "hide")
    assert mtp_advice.advice_for(server) is None
    assert mtp_advice.advice_for(other)


@pytest.mark.ac("MLX-193:AC4")
@pytest.mark.parametrize("text", ["{", "[]", '{"mtp": 3}', '{"mtp": ["x"]}'])
def test_a_damaged_file_hides_nothing(home, text):
    server = _server(fast=True)
    _requests(server, 60, 4)
    (home / "data").mkdir()
    (home / "data" / "hidden-advice.json").write_text(text)
    assert mtp_advice.advice_for(server)
