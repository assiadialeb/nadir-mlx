"""The Macs page, and the usage by Mac (MLX-228)."""

from __future__ import annotations

import pytest
from django.urls import reverse
from django.utils import timezone

from orchestrator.gateway.upstream_concurrency import free_seat, seat_of
from orchestrator.lifecycle_services import ensure_instance_ready
from orchestrator.macs import links, load
from orchestrator.macs.identity import LinkError
from orchestrator.models import InferenceInstance, MacLink, UsageLine
from orchestrator.tests.company import model

pytestmark = [pytest.mark.ticket("MLX-228"), pytest.mark.django_db(transaction=True)]

GB = 1024**3
HREF = 'href="/macs/"'


@pytest.fixture()
def page(client, django_user_model, settings, tmp_path, monkeypatch):
    settings.NADIR_RUNTIME_STATE_DIR = tmp_path
    monkeypatch.setattr(load, "_total_bytes", lambda: 256 * GB)
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return client


@pytest.fixture()
def state(monkeypatch):
    """What the helper says of itself."""
    says = {"version": "0.7.9", "load": {"requests": 3, "used": 34 * GB, "total": 48 * GB}}

    def read(_link):
        if "error" in says:
            raise LinkError(says["error"])
        return says

    monkeypatch.setattr(links, "read_state", read)
    return says


def shown(page, name="macs", **asked):
    answer = page.get(reverse(name), asked)
    assert answer.status_code == 200
    return " ".join(answer.content.decode().split())


@pytest.mark.ac("AC6")
def test_ac6_the_page_shows_each_mac(two_macs, page, state):
    load._file().write_text("2")
    text = shown(page)
    for said in (
        "(this Mac)", "2 requests in progress", "of 256.0", "Laptop", "3 requests in progress", "34.0 GB of 48.0 GB",
        "Nadir 0.7.9", links.about_me()["version"], "chat", "Ready",
    ):
        assert said in text


@pytest.mark.ac("AC6")
@pytest.mark.parametrize("says, said", [
    ({"error": "It does not answer."}, "It does not answer."), ({"load": {"requests": -1}}, "Its answer cannot be read."),
])
def test_ac6_the_page_says_what_is_wrong(two_macs, page, state, says, said):
    state.update(says)
    MacLink.objects.update(is_here=False)
    text = shown(page)
    assert said in text
    assert "Its Mac does not answer" in text
    assert "0 requests in progress" in text  # This Mac: no file yet.
    InferenceInstance.objects.update(status="STOPPED")
    assert "No model in memory" in shown(page)


@pytest.mark.ac("AC6")
def test_ac6_the_page_is_there_only_with_a_helper(page, state):
    model("chat")
    assert HREF not in shown(page, "settings")
    assert page.get(reverse("macs")).url == reverse("settings_macs")
    MacLink.objects.create(role=MacLink.HELPER, name="Laptop", address="10.0.0.2", port=1, certificate="x")
    assert HREF in shown(page, "settings")
    assert HREF in shown(page, "settings_macs")


@pytest.mark.ac("AC6")
def test_ac6_the_page_is_for_the_administrator(two_macs, client, django_user_model):
    client.force_login(django_user_model.objects.create_user("ana"))
    assert client.get(reverse("macs")).status_code in (302, 403)
    client.post(reverse("macs_aside", args=[two_macs.mac.pk]), {"is_aside": "yes"})
    assert not MacLink.objects.get().is_aside


@pytest.mark.anyio
@pytest.mark.ac("AC6")
async def test_ac6_the_requests_are_told_to_the_page(two_macs, settings, tmp_path):
    settings.NADIR_RUNTIME_STATE_DIR = tmp_path / "new"
    assert load.tell_requests(None) == 0
    changed = load._file().stat().st_mtime_ns
    assert load.tell_requests(0) == 0
    assert load._file().stat().st_mtime_ns == changed
    from orchestrator.gateway.selectors import _gateway_target_from_instance

    async with free_seat([seat_of(_gateway_target_from_instance(two_macs.here))]):
        assert load.tell_requests(0) == 1
    assert load._file().read_text() == "1"


@pytest.mark.ac("AC5")
def test_ac5_a_mac_is_put_aside_and_used_again_from_the_page(two_macs, page, state):
    address = reverse("macs_aside", args=[two_macs.mac.pk])
    assert page.post(address, {"is_aside": "yes"}).url == reverse("macs")
    text = shown(page)
    assert "Put aside: it receives no new request." in text
    assert "You can update it" not in text  # It works on three requests.
    assert ensure_instance_ready("chat").helper == ""
    state["load"]["requests"] = 0
    text = shown(page)
    assert "You can update it" in text
    assert "Use Again" in text
    page.post(address, {"is_aside": "no"})
    assert "Put aside:" not in shown(page)
    assert ensure_instance_ready("chat").helper


@pytest.mark.ac("AC7")
def test_ac7_the_usage_can_be_filtered_by_mac(two_macs, page):
    for mac, tokens in ((None, 1001), (two_macs.mac.pk, 2002), (987, 4004)):
        UsageLine.objects.create(at=timezone.now(), model="chat", tokens_read=tokens, mac=mac)
    for asked, tokens in (("", "7,007"), ("administrator", "1,001"), (str(two_macs.mac.pk), "2,002"), ("removed", "4,004")):
        assert f'<td class="text-right">{tokens}</td>' in shown(page, "usage", mac=asked)
    assert "This Mac" in shown(page, "usage")
    assert "2002" in page.get(reverse("usage_file"), {"mac": two_macs.mac.pk}).content.decode()
    MacLink.objects.all().delete()
    assert InferenceInstance.objects.count() == 1
    text = shown(page, "usage", mac="removed")
    assert "This Mac" not in text


@pytest.mark.ac("AC7")
def test_ac7_the_totals_of_old_days_keep_the_mac(two_macs, monkeypatch):
    from orchestrator import usage

    old = timezone.now() - timezone.timedelta(days=800)
    for mac in (None, 5, 5):
        UsageLine.objects.create(at=old, model="chat", tokens_read=10, mac=mac)
    usage.make_totals_of_old_lines(timezone.now())
    assert sorted(UsageLine.objects.values_list("tokens_read", "mac"), key=str) == [(10, None), (20, 5)]
