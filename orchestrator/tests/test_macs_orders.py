"""The models of a helper, managed from the main Mac (MLX-242)."""

from __future__ import annotations

import httpx
import pytest
from django.urls import reverse
from fastapi.testclient import TestClient

from orchestrator.macs import fleet, links, orders, server
from orchestrator.macs.identity import LinkError
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.tests.company import model

pytestmark = [pytest.mark.ticket("MLX-242"), pytest.mark.django_db(transaction=True)]

ON_DEMAND = {"ops": {"lifecycle_mode": "on_demand"}}


@pytest.fixture()
def done(monkeypatch):
    """What the helper did, without any program."""
    calls = []
    monkeypatch.setattr(orders, "restart_instance_in_background", lambda row: calls.append(("start", row.model_name)))
    monkeypatch.setattr(orders, "request_instance_stop", lambda row: calls.append(("stop", row.model_name)))
    monkeypatch.setattr(orders, "delete_installed_model", lambda name: calls.append(("delete", name)))
    return calls


@pytest.fixture()
def helper():
    """This program is a helper that gave its permission. The client is its main Mac."""
    link = MacLink.objects.create(role=MacLink.MAIN, name="Studio", address="a", port=1, certificate="x", may_manage=True)
    with TestClient(server.create_app(link.pk), raise_server_exceptions=False) as main:
        yield main


@pytest.fixture()
def boss(client, django_user_model):
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return client


@pytest.fixture()
def managed(two_macs):
    """``chat`` only on the laptop, that lets this Mac manage it."""
    two_macs.here.delete()
    MacLink.objects.update(may_manage=True)
    InferenceInstance.anywhere.update(same_as=None)
    two_macs.there.refresh_from_db()
    return two_macs


def says(monkeypatch, status=200, **answer):
    """The laptop answers this. Returns what it received."""
    asked = []

    def reply(request):
        asked.append((request.method, request.url.path))
        return httpx.Response(status, json=answer)

    monkeypatch.setattr(links, "client", lambda _link: httpx.Client(transport=httpx.MockTransport(reply), base_url="https://mac"))
    return asked


def page_text(client, **asked):
    return " ".join(client.get(reverse("servers"), asked).content.decode().split())


# --- On a helper ---


@pytest.mark.ac("AC8")
def test_ac8_nothing_is_done_without_the_permission(helper, done):
    row = model("chat")
    assert helper.get("/state").json()["may_manage"] is True
    MacLink.objects.update(may_manage=False)  # Taken back while the port is open.
    assert helper.get("/state").json()["may_manage"] is False
    assert [helper.post(f"/models/{row.pk}/{order}").status_code for order in orders.Order] == [403] * 3
    assert done == []


@pytest.mark.ac("AC8")
def test_ac8_the_permission_is_off_until_an_administrator_of_the_helper_gives_it(boss, client, django_user_model):
    MacLink.objects.create(role=MacLink.MAIN, name="Studio", address="a", port=1, certificate="x")
    page = boss.get(reverse("settings_macs")).content.decode()
    assert "Let the main Mac manage my models" in page
    assert 'aria-checked="false"' in page
    address = reverse("settings_macs_manage")
    boss.post(address, {"may_manage": "yes"})
    assert MacLink.objects.get().may_manage
    assert 'aria-checked="true"' in boss.get(reverse("settings_macs")).content.decode()
    boss.post(address, {"may_manage": "no"})
    assert not MacLink.objects.get().may_manage
    client.force_login(django_user_model.objects.create_user("ana"))
    assert client.post(address, {"may_manage": "yes"}).status_code == 403
    assert not MacLink.objects.get().may_manage


@pytest.mark.ac("AC8")
def test_ac8_a_main_mac_cannot_give_itself_the_permission(boss):
    MacLink.objects.create(role=MacLink.HELPER, name="Laptop", address="a", port=1, certificate="x")
    boss.post(reverse("settings_macs_manage"), {"may_manage": "yes"})
    assert not MacLink.objects.get().may_manage


@pytest.mark.ac("AC7")
@pytest.mark.parametrize("status, config, order, expected", [
    ("STOPPED", {}, "start", [("start", "chat")]), ("RUNNING", {}, "start", []), ("RUNNING", {}, "stop", [("stop", "chat")]),
    ("RUNNING", ON_DEMAND, "stop", [("stop", "chat")]), ("RUNNING", {}, "delete", [("delete", "chat")]),
])
def test_ac7_the_helper_obeys(helper, done, status, config, order, expected):
    row = model("chat", status=status, **config)
    assert helper.post(f"/models/{row.pk}/{order}").status_code == 200
    assert done == expected


@pytest.mark.ac("AC7")
def test_ac7_a_model_that_sleeps_stays_off(helper, done):
    row = model("chat", status="STOPPED", **ON_DEMAND)
    assert helper.post(f"/models/{row.pk}/stop").status_code == 200
    row.refresh_from_db()
    assert row.server_config["ops"]["lifecycle_mode"] == "manual"
    assert done == []


@pytest.mark.ac("AC7")
def test_ac7_only_the_orders_of_the_list(helper, done, monkeypatch):
    row = model("chat")
    assert helper.post(f"/models/{row.pk}/run").status_code == 422
    assert helper.post("/models/..%2Fchat/delete").status_code in (404, 422)
    assert helper.post(f"/models/{row.pk + 1}/delete").status_code == 404
    assert done == []

    def busy(_name):
        raise ValueError("Cannot delete a model while a benchmark run is active.")

    monkeypatch.setattr(orders, "delete_installed_model", busy)
    refused = helper.post(f"/models/{row.pk}/delete")
    assert (refused.status_code, refused.json()["detail"]) == (409, "Cannot delete a model while a benchmark run is active.")


# --- On the main Mac ---


@pytest.mark.ac("AC4")
def test_ac4_the_page_says_which_mac_has_the_model(managed, boss):
    text = page_text(boss)
    assert "Only on Laptop" in text
    assert "Available to your apps" in text
    assert "Only on Laptop" in page_text(boss, cap="TEXT", q="lap")
    assert "Laptop" not in page_text(boss, cap="TTS")
    assert "Laptop" not in page_text(boss, q="nothing")


@pytest.mark.ac("AC4")
def test_ac4_a_model_of_two_macs_is_not_only_there(two_macs, boss):
    text = page_text(boss)
    assert "Only on Laptop" not in text
    assert "On Laptop" in text


@pytest.mark.ac("AC9")
def test_ac9_the_only_mac_does_not_answer(managed, boss):
    before = boss.get(reverse("servers_state")).json()["state"]
    MacLink.objects.update(is_here=False)
    assert boss.get(reverse("servers_state")).json()["state"] != before
    text = page_text(boss)
    assert "Not available" in text
    assert "your apps cannot use it until this Mac is back" in text
    assert reverse("macs_order", args=[managed.there.pk, "stop"]) not in text


@pytest.mark.ac("AC9")
def test_ac9_a_model_that_is_not_used_says_why(managed, boss):
    MacLink.objects.update(is_aside=True)
    assert "Laptop receives no new request" in page_text(boss)
    InferenceInstance.anywhere.update(problem="They are not the same.")
    assert "They are not the same." in page_text(boss)
    InferenceInstance.anywhere.update(status="STOPPED")
    assert "Stopped" in page_text(boss)


@pytest.mark.ac("AC7")
@pytest.mark.parametrize("order, said", [
    ("start", "is starting on Laptop"), ("stop", "is off on Laptop"), ("delete", "is deleted on Laptop"),
])
def test_ac7_an_order_goes_to_the_mac_of_the_model(managed, boss, monkeypatch, order, said):
    asked = says(monkeypatch, done=True)
    answer = boss.post(reverse("macs_order", args=[managed.there.pk, order]), follow=True)
    assert asked == [("POST", f"/models/7/{order}")]
    assert said in answer.content.decode()


@pytest.mark.ac("AC7")
@pytest.mark.parametrize("status, answer, said", [
    (409, {"detail": "It is busy."}, "Laptop: It is busy."), (500, {}, "Laptop: it could not do it."),
    (422, {"detail": [{"msg": "x"}]}, "Laptop: it could not do it."),
])
def test_ac7_the_reason_of_a_refusal_is_shown(managed, monkeypatch, status, answer, said):
    says(monkeypatch, status, **answer)
    with pytest.raises(LinkError, match=said):
        orders.ask(managed.there, orders.Order.STOP)


@pytest.mark.ac("AC7")
def test_ac7_a_mac_that_does_not_answer(managed, boss, monkeypatch):
    def nobody(_request):
        raise httpx.ConnectError("off")

    monkeypatch.setattr(links, "client", lambda _link: httpx.Client(transport=httpx.MockTransport(nobody), base_url="https://mac"))
    answer = boss.post(reverse("macs_order", args=[managed.there.pk, "stop"]), follow=True)
    assert "Laptop does not answer." in answer.content.decode()


@pytest.mark.ac("AC7")
def test_ac7_only_an_administrator_and_only_the_models_of_others(managed, boss, client, django_user_model, monkeypatch):
    asked = says(monkeypatch, done=True)
    assert boss.post(reverse("macs_order", args=[managed.there.pk, "run"])).status_code == 404
    assert boss.post(reverse("macs_order", args=[model("mine").pk, "delete"])).status_code == 404
    assert boss.get(reverse("macs_order", args=[managed.there.pk, "delete"])).status_code == 405
    client.force_login(django_user_model.objects.create_user("ana"))
    assert client.post(reverse("macs_order", args=[managed.there.pk, "delete"])).status_code == 403
    assert asked == []


@pytest.mark.ac("AC8")
def test_ac8_the_page_offers_nothing_without_the_permission(managed, boss):
    address = reverse("macs_order", args=[managed.there.pk, "delete"])
    assert address in page_text(boss)
    MacLink.objects.update(may_manage=False)
    text = page_text(boss)
    assert address not in text
    assert "Let the main Mac manage my models" in text


@pytest.mark.anyio
@pytest.mark.ac("AC8")
@pytest.mark.parametrize("said, kept", [({"may_manage": True}, True), ({"may_manage": "yes"}, False), ({}, False)])
async def test_ac8_the_main_mac_keeps_what_the_helper_says(two_macs, monkeypatch, said, kept):
    async def state(_helper):
        return {**links.about_me(), "engines": [], "addresses": [], **said}

    monkeypatch.setattr(fleet, "_ask", state)
    await fleet._look_at(two_macs.helper)
    assert (await MacLink.objects.aget()).may_manage is kept
