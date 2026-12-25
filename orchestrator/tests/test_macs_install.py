"""A model installed on another Mac from the main one (MLX-242)."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from types import SimpleNamespace

import pytest
from django.urls import reverse

from orchestrator import downloader
from orchestrator.instance_locks import download_lock, is_downloading
from orchestrator.macs import fleet, place
from orchestrator.models import InferenceInstance, MacLink, ModelDownload
from orchestrator.tests.company import model
from orchestrator.tests.test_discover_page import _facts, _names, found
from orchestrator.tests.test_macs_orders import boss, helper, managed, says

__all__ = ["boss", "found", "helper", "managed"]
pytestmark = [pytest.mark.ticket("MLX-242"), pytest.mark.django_db(transaction=True)]

GIB = 1024**3
REPO = "maker/Zeta-8B-4bit"


@pytest.fixture()
def hub(monkeypatch, settings, tmp_path):
    """Hugging Face, without the network. The downloads wait in the list."""
    settings.MODELS_DIR, settings.NADIR_RUNTIME_STATE_DIR = str(tmp_path / "models"), str(tmp_path / "state")
    (tmp_path / "models").mkdir()
    waiting = []

    class Thread:
        def __init__(self, target, args, daemon):
            self.start = lambda: waiting.append(lambda: target(*args))

    def write(local_dir, **_options):
        folder = tmp_path / "models" / "Zeta-8B-4bit"
        folder.mkdir(exist_ok=True)
        (folder / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}))
        (folder / "model.safetensors").write_bytes(b"weights")

    monkeypatch.setattr(downloader, "threading", SimpleNamespace(Thread=Thread))
    monkeypatch.setattr(downloader, "refuse_unknown_architecture", lambda *_: None)
    monkeypatch.setattr(downloader, "snapshot_download", write)
    monkeypatch.setattr(downloader, "start_if_first", lambda name: pytest.fail("Only a model of this Mac starts by itself."))
    monkeypatch.setattr(place, "is_port_free", lambda _port: True)
    return waiting


@pytest.fixture()
def laptop(managed):
    """A small Mac: 16 GB of memory, 60 GB of free disk."""
    MacLink.objects.update(place=place.Place(
        chip="Apple M1", memory=16 * GIB, gpu_memory=12 * GIB, free_disk=60 * 1000**3,
    ).model_dump())
    return MacLink.objects.get()


def tell(link, **downloads):
    link.place["downloads"] = [{"repo_id": REPO, **downloads}]
    link.save()


# --- On a helper ---


@pytest.mark.ac("AC1")
def test_ac1_the_helper_downloads_the_model_then_adds_it_off(helper, hub):
    assert helper.post("/downloads", json={"repo_id": REPO}).json() == {"done": True}
    [work] = hub
    with download_lock(REPO):
        [shown] = helper.get("/state").json()["place"]["downloads"]
    assert (shown["repo_id"], shown["status"]) == (REPO, "DOWNLOADING")
    assert not InferenceInstance.objects.exists()
    work()
    row = InferenceInstance.objects.get()
    assert (row.model_name, row.launch_mode, row.status, row.desired_state) == ("Zeta-8B-4bit", "TEXT", "STOPPED", "stopped")
    assert not row.server_config.get("trust_remote_code")
    state = helper.get("/state").json()
    assert state["place"]["downloads"] == []
    assert [engine["folder"] for engine in state["engines"]] == ["Zeta-8B-4bit"]
    helper.post("/downloads", json={"repo_id": REPO})  # Already there.
    assert InferenceInstance.objects.count() == 1


@pytest.mark.ac("AC1")
def test_ac1_a_model_already_on_the_disk_joins_the_list(helper, hub):
    downloader.snapshot_download(local_dir="")
    model("other", port=11400)
    assert helper.post("/downloads", json={"repo_id": REPO}).status_code == 200
    assert hub == []
    assert InferenceInstance.objects.get(model_name="Zeta-8B-4bit").port == 11401


@pytest.mark.ac("AC1")
def test_ac1_the_reason_of_a_failure_is_announced(helper, hub, monkeypatch):
    def stop(**_options):
        raise OSError("No space left on device")

    monkeypatch.setattr(downloader, "snapshot_download", stop)
    helper.post("/downloads", json={"repo_id": REPO})
    hub.pop()()
    [shown] = helper.get("/state").json()["place"]["downloads"]
    assert (shown["status"], shown["error"]) == ("FAILED", "No space left on device")


@pytest.mark.ac("AC1")
def test_ac1_a_download_that_a_restart_interrupted_does_not_last_for_ever(helper, hub):
    helper.post("/downloads", json={"repo_id": REPO})
    hub.clear()  # The program stops here.
    [shown] = helper.get("/state").json()["place"]["downloads"]
    assert (shown["status"], shown["error"]) == ("FAILED", "Download interrupted by server restart.")
    helper.post("/downloads", json={"repo_id": REPO})
    assert len(hub) == 1


@pytest.mark.ac("AC1")
def test_ac1_one_download_at_a_time_for_a_model(helper, hub, monkeypatch):
    monkeypatch.setattr(downloader, "USER_ACTION_SLOT_WAIT_SECONDS", 0.15)
    helper.post("/downloads", json={"repo_id": REPO})
    with download_lock(REPO) as is_mine:
        assert is_mine
        assert is_downloading(REPO)
        assert helper.post("/downloads", json={"repo_id": REPO}).status_code == 200
        hub.pop()()  # Another program does it.
        assert ModelDownload.objects.get().status == "DOWNLOADING"
    assert hub == []
    assert not is_downloading(REPO)


@pytest.mark.ac("AC1")
def test_ac1_a_model_that_cannot_be_added_stays_downloaded(helper, hub, monkeypatch):
    monkeypatch.setattr(place, "is_port_free", lambda _port: False)
    helper.post("/downloads", json={"repo_id": REPO})
    hub.pop()()
    assert ModelDownload.objects.get().status == "COMPLETED"
    refused = helper.post("/downloads", json={"repo_id": REPO})
    assert (refused.status_code, refused.json()["detail"]) == (409, "This Mac has no place for one more model.")


@pytest.mark.ac("AC8")
def test_ac8_nothing_is_installed_nor_said_without_the_permission(helper, hub):
    MacLink.objects.update(may_manage=False)
    assert helper.post("/downloads", json={"repo_id": REPO}).status_code == 403
    assert helper.get("/state").json()["place"] == {}
    assert not ModelDownload.objects.exists()


@pytest.mark.ac("AC8")
@pytest.mark.parametrize("name", ["", "Zeta", "../../etc/passwd", "/tmp/model", "https://example.com/a", "maker/.."])
def test_ac8_only_a_name_of_hugging_face_is_accepted(helper, hub, name):
    assert helper.post("/downloads", json={"repo_id": name}).status_code == 409
    assert hub == []


@pytest.mark.ac("AC2")
def test_ac2_the_free_disk_of_the_models_is_announced(helper, hub, settings, tmp_path):
    free = helper.get("/state").json()["place"]["free_disk"]
    assert free % 1000**3 == 0
    settings.MODELS_DIR = str(tmp_path / "unplugged")
    assert helper.get("/state").json()["place"]["free_disk"] is None


# --- On the main Mac ---


@pytest.mark.ac("AC2")
def test_ac2_the_sizes_are_compared_with_the_chosen_mac(found, laptop, boss):
    def page(**query):
        return boss.get(reverse("models"), {"tab": "hub", **query}).content.decode()

    assert _facts(page(), "Zeta-8B-4bit")["This Mac"] == "Fits this Mac"
    there = page(mac=str(laptop.pk))
    assert "Apple M1, 16 GB of memory" in there
    assert "Good choices for Laptop" in there
    assert f'<option value="{laptop.pk}" selected>Laptop</option>' in there
    assert _facts(there, "Alpha-200B-4bit")["Laptop"] == "Too large for Laptop"
    assert there.count(f'<input type="hidden" name="mac" value="{laptop.pk}">') == 3
    laptop.place["free_disk"] = 1000**3
    laptop.save()
    there = page(mac=str(laptop.pk))
    assert _facts(there, "Zeta-8B-4bit")["Laptop"] == "Not enough free disk"
    assert _names(page(mac=str(laptop.pk), fits_mac="1")) == []


@pytest.mark.ac("AC1")
def test_ac1_the_page_says_what_the_chosen_mac_has(found, laptop, boss):
    def card(status_of="Zeta-8B-4bit"):
        html = boss.get(reverse("models"), {"tab": "hub", "mac": laptop.pk}).content.decode()
        return next(part for part in html.split("<article")[1:] if status_of in part)

    ModelDownload.objects.create(repo_id=REPO, local_path="/x", status="COMPLETED")  # Here, not there.
    assert "Get Zeta-8B-4bit" in card()
    tell(laptop, status="DOWNLOADING", done="1 GB so far")
    assert "Downloading…" in card()
    tell(laptop, status="FAILED", error="No network there")
    assert "No network there" in card()
    InferenceInstance.anywhere.filter(mac=laptop).update(model_name="Zeta-8B-4bit")
    assert "On Laptop</span>" in card()


@pytest.mark.ac("AC1")
def test_ac1_the_wish_goes_to_the_chosen_mac_only(laptop, boss, monkeypatch, mocker):
    here = mocker.patch("orchestrator.views.start_model_download")
    sent = says(monkeypatch, done=True)
    form = {"repo_id": REPO, "tab": "hub", "mac": str(laptop.pk)}
    answer = boss.post(reverse("download"), form)
    assert sent == [("POST", "/downloads", {"repo_id": REPO})]
    assert f"mac={laptop.pk}" in answer.url
    says(monkeypatch, 409, detail="No engine of Nadir knows it.")
    assert "Laptop: No engine of Nadir knows it." in boss.post(reverse("download"), form, follow=True).content.decode()
    here.assert_not_called()


@pytest.mark.ac("AC8")
def test_ac8_another_mac_is_never_replaced_by_this_one(found, laptop, boss, client, django_user_model, monkeypatch, mocker):
    here = mocker.patch("orchestrator.views.start_model_download")
    sent = says(monkeypatch, done=True)
    form = {"repo_id": REPO, "tab": "hub", "mac": str(laptop.pk)}
    for change in ({"is_here": False}, {"is_here": True, "may_manage": False}):
        MacLink.objects.update(**change)
        assert "Install on" not in boss.get(reverse("models"), {"tab": "hub"}).content.decode()
        boss.post(reverse("download"), form)
        assert "does not let you manage" in boss.get(reverse("models"), {"tab": "hub", "mac": laptop.pk}).content.decode()
    boss.post(reverse("download"), {**form, "mac": "x"})
    MacLink.objects.update(may_manage=True)
    client.force_login(django_user_model.objects.create_user("ana"))
    client.post(reverse("download"), form)
    assert sent == []
    here.assert_not_called()


@pytest.mark.ac("AC1")
def test_ac1_the_models_page_follows_the_download(laptop, boss):
    before = boss.get(reverse("servers_state")).json()
    tell(laptop, status="DOWNLOADING", done="1 GB so far")
    during = boss.get(reverse("servers_state")).json()
    assert during["state"] != before["state"]
    assert during["downloads"] == {f"{laptop.pk}-{REPO}": "1 GB so far"}
    page = boss.get(reverse("servers")).content.decode()
    assert f'data-download="{laptop.pk}-{REPO}">1 GB so far' in page
    assert "On Laptop" in page
    tell(laptop, status="DOWNLOADING", done="2 GB so far")
    assert boss.get(reverse("servers_state")).json()["state"] == during["state"]  # Only the text changes.


@pytest.mark.ac("AC1")
@pytest.mark.parametrize("given, kept", [
    ({"free_disk": 5, "downloads": [{"repo_id": REPO, "status": "DOWNLOADING"}]}, 5),
    (None, None), ({"downloads": [{"repo_id": "../x", "status": "FAILED"}]}, 60 * 1000**3),
])
def test_ac1_the_gateway_keeps_what_the_helper_announces(laptop, monkeypatch, given, kept):
    async def answer(_helper, _address=""):
        return {**fleet.links.about_me(), "engines": [], "may_manage": True, "place": given}

    monkeypatch.setattr(fleet, "_ask", answer)
    monkeypatch.setattr(fleet, "_move", lambda *_: asyncio.sleep(0, False))
    with suppress(ValueError):
        asyncio.run(fleet._look_at(fleet._Helper(laptop, None)))
    laptop.refresh_from_db()
    assert laptop.place["free_disk"] == kept
