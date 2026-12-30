"""MLX-295: the page offers to share a model that is too large for this Mac, and shows the part of each Mac."""

from __future__ import annotations

import html
import json
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
from django.urls import reverse

from mlx_orchestrator.version import nadir_version
from orchestrator import gpu_memory, model_rows
from orchestrator.macs import engines, links, offer, split
from orchestrator.macs.place import Place
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.tests.company import model

pytestmark = [pytest.mark.ticket("MLX-295"), pytest.mark.django_db(transaction=True)]

GB = 1024**3
SWITCH = 'aria-label="Run big'


@pytest.fixture()
def big(client, django_user_model, settings, tmp_path, monkeypatch):
    """A model of 61 layers that needs 228 GB, a Mac that can give 200, and a laptop that has 40 free."""
    settings.MODELS_DIR, settings.LOGS_DIR = str(tmp_path / "models"), str(tmp_path / "logs")
    settings.NADIR_RUNTIME_STATE_DIR = tmp_path
    folder = tmp_path / "models" / "big"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "architectures": ["ForCausalLM"]}))
    names = {f"model.layers.{layer}.w": f"model-{1 if layer < 9 else 2}.safetensors" for layer in range(61)}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {**names, "norm": "model-1.safetensors"}}))
    for number, size in ((1, 34), (2, 170)):
        with (folder / f"model-{number}.safetensors").open("wb") as file:
            file.truncate(size * 10**9)  # It takes no place on the disk.
    mac = MacLink.objects.create(
        role=MacLink.HELPER, name="MacBook Pro", address="10.0.0.2", port=1, certificate="x", is_here=True, may_manage=True,
        place=Place(room=40 * GB, gpu_memory=44 * GB, speed=546 * 10**9, free_disk=489 * 10**9, version=nadir_version()).model_dump())
    row = model("big", status="STOPPED")
    there = InferenceInstance.anywhere.create(
        mac=mac, model_name="big", port=0, same_as=row, status="STOPPED",
        elsewhere={
            "id": 1, "copy_of": row.pk, "facts": engines.Facts(files="files", template="template").model_dump(mode="json")})
    big = SimpleNamespace(
        page=client, row=row, mac=mac, there=there, started=[], room=200, slow="", whole=int(228 * GB), can_be_cut=True)
    layer = int(228 * GB / 1.15 / 61)

    monkeypatch.setattr(engines, "fingerprints", lambda _row: ("files", "template"))
    monkeypatch.setattr(offer, "gpu_limit_bytes", lambda: 200 * GB)
    monkeypatch.setattr(offer, "gpu_room_bytes", lambda **_given: big.room * GB)
    monkeypatch.setattr(offer, "load_mac_hardware_profile", lambda: SimpleNamespace(chip_label="Apple M5 Ultra"))
    monkeypatch.setattr(offer, "estimate_instance_footprint", lambda *_given, **_mode: SimpleNamespace(
        total_bytes=big.whole, kv_bytes=0, prompt_cache_bytes=0))
    monkeypatch.setattr(offer.split, "read_weights", lambda _folder: split.Weights((layer,) * 61, 0))
    monkeypatch.setattr(offer.split, "can_be_cut", lambda _config: big.can_be_cut)
    monkeypatch.setattr(offer.links, "slow_link", lambda _link: big.slow)
    monkeypatch.setattr(offer, "restart_instance_in_background", big.started.append)
    offer._weights.cache_clear()
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return big


def shown(big):
    answer = big.page.get(reverse("servers"))
    assert answer.status_code == 200
    return " ".join(answer.content.decode().split())


def click(big, **changes):
    """What the window sends."""
    window = re.search(r'<dialog[^>]*id="share-.*?</dialog>', shown(big))[0]
    sent = {name: html.unescape(value) for name, value in re.findall(r'name="(\w+)" value="([^"]*)"', window)} | changes
    return big.page.post(reverse("macs_share"), sent, follow=True).content.decode()


@pytest.mark.ac("MLX-295:AC1")
def test_the_page_offers_to_share_a_model_that_is_too_large(big):
    text = shown(big)
    assert "Too large for this Mac alone.</strong> It needs 228 GB, and this Mac can give 200 GB." in text
    assert "This Mac and MacBook Pro can run it together. Sharing makes it run, not run faster." in text
    assert "Share Between Macs…" in text


@pytest.mark.ac("MLX-295:AC1")
@pytest.mark.parametrize("change", ["fits", "too small", "alone", "aside", "not allowed", "away", "other files", "no speed"])
def test_no_offer_when_it_is_useless_or_impossible(big, change):
    if change == "fits":
        big.whole = 199 * GB
    elif change in ("too small", "alone", "no speed"):
        room = {"too small": 10, "alone": 300, "no speed": 40}[change] * GB
        MacLink.objects.update(place=Place(room=room, gpu_memory=room, speed=None if change == "no speed" else 1, version=nadir_version()).model_dump())
    elif change == "other files":
        big.there.elsewhere["facts"]["files"] = "others"
        big.there.save()
    else:
        MacLink.objects.update(**{
            "aside": {"is_aside": True}, "not allowed": {"may_manage": False}, "away": {"is_here": False}}[change])
    text = shown(big)
    assert "Share Between Macs…" not in text and "Too large for this Mac" not in text


@pytest.mark.ac("MLX-295:AC1")
def test_only_an_administrator_gets_the_offer(big, django_user_model):
    big.page.force_login(django_user_model.objects.create_user("someone"))
    assert "Too large for this Mac" not in shown(big)
    assert big.page.post(reverse("macs_share"), {}).status_code in (302, 403) and not big.started


@pytest.mark.ac("MLX-295:AC1")
def test_the_page_says_when_the_files_are_missing(big):
    big.there.delete()
    text = shown(big)
    assert "MacBook Pro does not have the files yet" in text and "489 GB free." in text
    assert f'mac={big.mac.pk}&amp;q=big" class="btn btn--main w-full">Add to MacBook Pro…' in text
    assert "Share Between Macs…" not in text


@pytest.mark.ac("MLX-295:AC1")
def test_the_page_says_when_other_models_take_the_memory(big):
    big.room = 100
    text = shown(big)
    assert "This Mac and MacBook Pro can run it together, when their other models are off." in text
    assert "Share Between Macs…" not in text


@pytest.mark.ac("MLX-295:AC2")
def test_the_window_shows_the_part_of_each_mac(big):
    text = shown(big)
    assert "Share big between 2 Macs?" in text
    parts = re.findall(r"(\d+) GB free for it.*?(\d+) GB</span><span class=\"text-slate-500\">(\d+) layers", text)
    assert parts == [("200", "198", "53"), ("40", "30", "8")]
    assert 'name="layers" value="53,8"' in text and f'name="macs" value="{big.mac.pk}"' in text


@pytest.mark.ac("MLX-295:AC2")
def test_the_switch_opens_the_window_too(big):
    text = shown(big)
    assert f'id="share-server-{big.row.pk}"' in text
    # Once in the details, and on each switch that would start it on this Mac alone.
    assert text.count(f'data-share="share-server-{big.row.pk}"') == 3


@pytest.mark.ac("MLX-295:AC2")
def test_sharing_does_what_the_window_showed(big):
    assert "big is starting on 2 Macs." in click(big)
    big.row.refresh_from_db()
    part = big.row.shared.pop("part")
    assert big.row.shared == {"parts": [53, 8], "macs": [big.mac.pk], "mode": "TEXT"}
    assert part * big.whole == pytest.approx(198 * GB, rel=0.01)
    assert big.started == [big.row]


@pytest.mark.ac("MLX-295:AC2")
def test_nadir_does_not_warn_about_the_part_that_it_chose(big, monkeypatch):
    """The files also hold what a shared model does not load: the layers alone would count too much."""
    monkeypatch.setattr(gpu_memory, "_need", lambda *_given: big.whole)
    monkeypatch.setattr(gpu_memory, "gpu_limit_bytes", lambda: 200 * GB)
    big.row.shared = {"parts": [60, 1], "part": 198 / 228}
    assert gpu_memory.instance_start_warning(big.row) == ""
    del big.row.shared["part"]
    assert "It needs about 224 GB" in gpu_memory.instance_start_warning(big.row)


@pytest.mark.ac("MLX-295:AC2")
@pytest.mark.parametrize("change", [{"layers": "50,11"}, {"macs": "99"}, {"layers": "x"}, {"mode": "IMAGE"}])
def test_nothing_starts_when_the_parts_are_not_those_shown(big, change):
    click(big, **change)
    big.row.refresh_from_db()
    assert big.row.shared == {} and not big.started


@pytest.mark.ac("MLX-295:AC2")
def test_a_model_that_started_in_between_is_left_alone(big):
    shown(big)
    given = {"instance": big.row, "model": "big", "mode": "TEXT", "settings": "", "layers": [53, 8], "macs": [big.mac.pk],
             "downloads": [0]}
    big.row.status = "RUNNING"
    with pytest.raises(ValueError, match="Look at the parts again"):
        offer.share(None, given)


@pytest.mark.ac("MLX-295:AC2")
def test_a_model_never_used_on_this_mac_takes_the_settings_of_the_other_one(big):
    big.row.delete()
    big.there.refresh_from_db()
    big.there.elsewhere = {"id": 1, "facts": big.there.elsewhere["facts"]}
    big.there.server_config = {"model_id": "assistant"}
    big.there.save()
    assert "Share Between Macs…" in shown(big)
    click(big)
    (row,) = big.started
    assert (row.model_name, row.launch_mode, row.server_config["model_id"]) == ("big", "TEXT", "assistant")
    assert row.shared["parts"] == [53, 8]


@pytest.mark.ac("MLX-295:AC3")
def test_the_window_tells_the_truth_about_the_speed(big):
    text = shown(big)
    assert "The model runs, but not faster than on one Mac." in text and "Linked by a fast cable." in text
    big.slow = "Wi-Fi"
    text = shown(big)
    assert "Slow link: Wi-Fi.</strong> The answers will be slower." in text and "Linked by a fast cable." not in text


@pytest.mark.ac("MLX-295:AC3")
def test_a_slow_network_is_known_on_both_sides(monkeypatch):
    address = lambda text: [SimpleNamespace(family=links.socket.AF_INET, address=text)]  # noqa: E731
    monkeypatch.setattr(links.psutil, "net_if_addrs", lambda: {
        "en1": address("10.0.0.1"), "en9": address("169.254.1.1"), "en0": address("10.1.0.1"), "bridge0": address("127.0.0.1"),
        "en8": address("10.2.0.1")})
    monkeypatch.setattr(links.psutil, "net_if_stats", lambda: {
        "en1": SimpleNamespace(speed=0), "en9": SimpleNamespace(speed=100), "en0": SimpleNamespace(speed=100),
        "en8": SimpleNamespace(speed=10000)})
    monkeypatch.setattr(links.subprocess, "run", lambda *_given, **_options: SimpleNamespace(
        stdout="Hardware Port: Ethernet\nDevice: en0\n\nHardware Port: Wi-Fi\nDevice: en1\n"))
    links._wifi_card.cache_clear()
    slow = links.my_slow_addresses()
    assert slow == {"10.0.0.1": "Wi-Fi", "169.254.1.1": "USB 2 cable", "10.1.0.1": "100 Mb/s Ethernet"}
    assert Place(slow=slow).model_dump()["slow"] == slow

    there = MacLink(address="127.0.0.1", port=9, place={"slow": {"127.0.0.1": "Wi-Fi"}})
    assert links.slow_link(there) == "Wi-Fi"  # This side is fast: the other one tells.
    there.place = {}
    assert links.slow_link(there) == ""
    monkeypatch.setattr(links, "my_slow_addresses", lambda: {"127.0.0.1": "USB 2 cable"})
    assert links.slow_link(there) == "USB 2 cable"
    there.address = "no such name"
    assert links.slow_link(there) == ""


def test_without_the_tool_of_macos_no_network_is_wifi(monkeypatch):
    def fail(*_given, **_options):
        raise subprocess.TimeoutExpired("networksetup", 5)

    monkeypatch.setattr(links.subprocess, "run", fail)
    links._wifi_card.cache_clear()
    assert links._wifi_card() == ""
    links._wifi_card.cache_clear()


@pytest.mark.ac("MLX-295:AC4")
def test_the_page_says_when_this_kind_of_model_cannot_be_shared(big):
    big.can_be_cut = False
    text = shown(big)
    assert "Too large for this Mac.</strong> It needs 228 GB" in text
    assert "Nadir cannot share this kind of model between Macs yet." in text and "Share Between Macs…" not in text


@pytest.mark.ac("MLX-295:AC4")
def test_the_engine_says_which_models_can_be_cut(monkeypatch):
    class Cut:
        layers = property(lambda self: self.model.pipeline_layers)

    class Whole:
        layers = property(lambda self: self.model.layers)

    def classes(config):
        if config["model_type"] == "olmo":
            sys.exit(1)
        return ({"deepseek_v41": Cut, "gpt_oss": Whole}[config["model_type"]],)

    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", SimpleNamespace(_get_classes=classes))
    assert split.can_be_cut({"model_type": "deepseek_v41"})
    for config in ({"model_type": "gpt_oss"}, {"model_type": "new"}, {"model_type": "olmo"}, {},
                   {"model_type": "deepseek_v41", "model_file": "own.py"}):
        assert not split.can_be_cut(config)
    from orchestrator.model_utils import _mlx_lm_supports_config

    assert not _mlx_lm_supports_config({"model_type": "olmo"})


@pytest.fixture()
def running(big):
    big.row.shared, big.row.status = {"parts": [53, 8], "macs": [big.mac.pk], "mode": "TEXT"}, "RUNNING"
    big.row.desired_state = "running"
    big.row.save()
    return big


@pytest.mark.ac("MLX-295:AC5")
def test_a_shared_model_is_one_line_with_one_switch(running, monkeypatch):
    monkeypatch.setattr("orchestrator.views.refresh_instance_health", lambda _row: None)
    text = shown(running)
    assert "Shared: This Mac, MacBook Pro" in text and "Shared between 2 Macs" in text
    assert text.count("Runs its part") == 2 and "Where it runs" not in text
    assert text.count(SWITCH) == 1 and "on 2 Macs" not in text
    assert "Test its speed" in text


@pytest.mark.ac("MLX-295:AC5")
def test_the_page_says_which_mac_a_model_waits_for(running, monkeypatch):
    InferenceInstance.objects.update(status="FAILED")
    MacLink.objects.update(is_here=False)
    text = shown(running)
    assert "Waits for MacBook Pro" in text and "Does not answer" in text and "Ready to start" in text
    assert "MacBook Pro does not answer.</strong> The model starts again by itself when this Mac is back." in text
    assert 'aria-checked="true"' in text  # The switch turns it off.
    assert "data-instance-transition" not in text and "could not start" not in text


@pytest.mark.ac("MLX-295:AC5")
def test_a_mac_that_is_no_longer_linked_is_told(running):
    InferenceInstance.objects.update(status="STOPPED")
    MacLink.objects.all().delete()
    text = shown(running)
    assert "A Mac that is no longer linked" in text and "Does not answer" in text
    assert "One of its Macs is no longer linked.</strong> Stop sharing this model, then share it again." in text


@pytest.mark.ac("MLX-295:AC5")
def test_the_user_can_stop_sharing(running, monkeypatch):
    stopped = []
    monkeypatch.setattr(offer, "stop_instance", lambda row, **given: stopped.append(given))
    InferenceInstance.objects.update(status="STOPPED")
    address = reverse("macs_stop_sharing", args=[running.row.pk])
    assert address in shown(running)
    assert "big is off, and no longer shared." in running.page.post(address, follow=True).content.decode()
    running.row.refresh_from_db()
    assert running.row.shared == {} and stopped == [{"desired_state": "stopped"}]


@pytest.mark.ac("MLX-295:AC5")
def test_a_failed_stop_keeps_the_model_shared(running, monkeypatch):
    def fail(*_given, **_options):
        raise RuntimeError("The port is still used.")

    monkeypatch.setattr(offer, "stop_instance", fail)
    text = running.page.post(reverse("macs_stop_sharing", args=[running.row.pk]), follow=True).content.decode()
    running.row.refresh_from_db()
    assert "The port is still used." in text and running.row.shared


@pytest.mark.ac("MLX-295:AC5")
def test_a_model_that_reads_pictures_is_told_and_comes_back(big, monkeypatch):
    big.row.launch_mode = "MULTIMODAL"
    big.row.save()
    assert "Shared, it reads text only, not pictures." in shown(big)
    click(big)
    big.row.refresh_from_db()
    assert (big.row.launch_mode, big.row.shared["mode"], big.row.server_config["model_id"]) == ("TEXT", "MULTIMODAL", "big")
    offer.stop_sharing(big.row)
    big.row.refresh_from_db()
    assert (big.row.launch_mode, big.row.shared, big.row.server_config["model_id"]) == ("MULTIMODAL", {}, "big")


def test_the_page_of_a_helper_shows_its_part(big, settings):
    MacLink.objects.all().delete()
    MacLink.objects.create(role=MacLink.MAIN, name="Mac Studio", address="10.0.0.1", port=1, certificate="y")
    before = model_rows.list_state()
    gpu_memory.tell_held([{"model": "big", "layers": 8, "of": 61, "size": 30 * GB}])
    assert model_rows.list_state() != before
    text = shown(big)
    assert "Shared with other Macs" in text and "8 of 61 layers · 30 GB" in text and "Runs its part" in text
    assert "For Mac Studio, that starts and stops it" in text
    assert "Part of big, for Mac Studio 30.0 GB" in text and SWITCH not in text


def test_a_held_file_of_a_former_version_counts_for_nothing(settings, tmp_path):
    settings.NADIR_RUNTIME_STATE_DIR = tmp_path
    (tmp_path / "held-for-other-macs").write_text("15")
    assert gpu_memory.held_for_others() == []
