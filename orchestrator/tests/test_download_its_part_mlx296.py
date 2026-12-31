"""MLX-296: each Mac downloads only the files of its layers, and never shows them as a model."""

from __future__ import annotations

import asyncio
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from django.urls import reverse
from fastapi.testclient import TestClient

from orchestrator import downloader, engine_shared, gpu_memory, instance_watchdog, server_manager
from orchestrator.macs import engines, files, offer, orders, parts, place, server, shared, split, tunnel
from orchestrator.macs.identity import LinkError
from orchestrator.models import InferenceInstance, MacLink, ModelDownload
from orchestrator.tests.test_share_button_mlx295 import GB, big, click, shown  # noqa: F401

pytestmark = [pytest.mark.ticket("MLX-296"), pytest.mark.django_db(transaction=True)]

COMMIT = "a" * 40
SMALL = {"config.json": b'{"model_type": "qwen3_5"}', "tokenizer.json": b"{}", "chat_template.jinja": b"{{ messages }}"}


def weights(layers):
    """A file of weights of 10 bytes for each layer."""
    names = [f"model.layers.{layer}.w" for layer in layers] or ["model.norm.weight"]
    header = json.dumps({
        name: {"dtype": "U8", "shape": [10], "data_offsets": [10 * n, 10 * n + 10]} for n, name in enumerate(names)}).encode()
    return struct.pack("<Q", len(header)) + header + bytes(10 * len(names))


def write_model(folder, only=None):
    """Four layers, one in each file, and what every Mac keeps in a fifth file."""
    folder.mkdir(parents=True, exist_ok=True)
    names = {f"model.layers.{layer}.w": f"model-{layer}.safetensors" for layer in range(4)}
    names |= {"model.norm.weight": "model-4.safetensors", "vision_tower.w": "model-5.safetensors"}
    small = SMALL | {"model.safetensors.index.json": json.dumps({"weight_map": names}).encode()}
    every = small | {f"model-{n}.safetensors": weights([n] if n < 4 else []) for n in range(6)}
    for name, content in every.items():
        if only is None or name in small or name in only:
            (folder / name).write_bytes(content)


@pytest.fixture()
def helper(settings, tmp_path, monkeypatch):
    """This program is a helper. Hugging Face is a folder. ``helper.asked`` holds what it was asked for."""
    settings.MODELS_DIR, settings.LOGS_DIR = str(tmp_path / "models"), str(tmp_path / "logs")
    settings.NADIR_RUNTIME_STATE_DIR = tmp_path
    (tmp_path / "models").mkdir()
    hub, folder = tmp_path / "hub", tmp_path / "models" / "big"
    write_model(hub)
    helper = SimpleNamespace(folder=folder, hub=hub, asked=[], error=None)

    def snapshot_download(*, local_dir, allow_patterns=None, ignore_patterns=(), **given):
        helper.asked.append((given, allow_patterns))
        if helper.error and allow_patterns:
            raise helper.error
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        for file in hub.iterdir():
            is_heavy = "*.safetensors" in ignore_patterns and file.suffix == ".safetensors"
            if not is_heavy and (allow_patterns is None or file.name in allow_patterns):
                (Path(local_dir) / file.name).write_bytes(file.read_bytes())

    for module in (files, downloader):
        monkeypatch.setattr(module, "snapshot_download", snapshot_download)
        monkeypatch.setattr(module, "huggingface_key", lambda: "key of this Mac")
    monkeypatch.setattr(downloader, "refuse_unknown_architecture", lambda *_given: None)
    # The download ends before the answer.
    monkeypatch.setattr(downloader, "threading", SimpleNamespace(
        Thread=lambda target, args, daemon: SimpleNamespace(start=lambda: target(*args))))
    monkeypatch.setattr(place, "gpu_room_bytes", lambda: GB)
    link = MacLink.objects.create(role=MacLink.MAIN, name="Studio", address="a", port=1, certificate="main", may_manage=True)
    with TestClient(server.create_app(link.pk), raise_server_exceptions=False) as helper.main:
        yield helper
    parts.stop_all()


def ask(helper, **changes):
    return helper.main.post("/parts/files", json={"repo_id": "org/big", "revision": COMMIT, "parts": [3, 1], "rank": 1, **changes})


def there(helper):
    return sorted(path.name for path in helper.folder.glob("*.safetensors"))


@pytest.mark.ac("MLX-296:AC1")
def test_the_helper_downloads_with_its_own_key(helper):
    assert ask(helper).status_code == 200
    assert [given for given, _files in helper.asked] == [
        {"repo_id": "org/big", "revision": COMMIT, "token": "key of this Mac"}] * 2


@pytest.mark.ac("MLX-296:AC2")
def test_only_the_files_of_its_layers_are_taken(helper):
    """The last Mac has the first layers. The part for pictures is not loaded: it is not taken."""
    ask(helper)
    assert there(helper) == ["model-0.safetensors", "model-4.safetensors"]
    said = place.Place.model_validate(helper.main.get("/state").json()["place"]).kept["big"]
    assert (said.parts, said.rank, set(said.files)) == ([3, 1], 1, {"model-0.safetensors", "model-4.safetensors"})
    # Another part: only what is missing comes, and nothing leaves.
    ask(helper, parts=[2, 1, 1], rank=1)
    assert there(helper) == ["model-0.safetensors", "model-1.safetensors", "model-4.safetensors"]
    assert split.read_weights(helper.folder).layers == (10, 10, 0, 0)


@pytest.mark.ac("MLX-296:AC2")
def test_a_part_starts_with_its_files_only(helper, monkeypatch):
    ask(helper)
    monkeypatch.setattr(gpu_memory, "gpu_limit_bytes", lambda: 100)
    monkeypatch.setattr(server_manager, "_prepare_model_for_launch", lambda *_given: None)
    asked = parts.Part(
        model="big", parts=[3, 1], rank=1, files=engines.part_fingerprint("big", [3, 1], 1), version="1", config={})
    monkeypatch.setattr(parts, "nadir_version", lambda: "1")
    assert parts._checked_size(asked) == 20
    command, _env = server_manager.part_command("big", 11400, {}, [3, 1])
    assert str(helper.folder) in command
    # The main Mac has all the files, and finds the same fingerprint.
    write_model(helper.folder)
    assert engines.part_fingerprint("big", [3, 1], 1) == asked.files
    (helper.folder / "model-0.safetensors").unlink()
    assert engines.part_fingerprint("big", [3, 1], 1) == ""
    with pytest.raises(ValueError, match="same files"):
        parts._checked_size(asked)


@pytest.mark.ac("MLX-296:AC4")
def test_a_part_is_never_a_model_of_this_mac(helper, client, django_user_model):
    ask(helper)
    assert server_manager.get_downloaded_models() == []
    assert not InferenceInstance.anywhere.exists() and not ModelDownload.objects.exists()
    assert helper.main.get("/state").json()["engines"] == []
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    text = " ".join(client.get(reverse("servers")).content.decode().split())
    assert "Shared with other Macs" in text and "Files of 1 of 4 layers" in text and "> Off</span>" in text.replace("</span>Off", "> Off")
    assert 'data-model="big"' in text and 'aria-label="Run big' not in text


@pytest.mark.ac("MLX-296:AC4")
def test_a_part_that_works_cannot_be_deleted(helper, client, django_user_model):
    ask(helper)
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    gpu_memory.tell_held([{"model": "big", "layers": 1, "of": 4, "size": 20}])
    assert "Runs its part" in client.get(reverse("servers")).content.decode()
    said = client.post(reverse("delete_model"), {"model_name": "big"}, follow=True).content.decode()
    assert "Stop sharing it there first." in said and helper.folder.exists()
    gpu_memory.tell_held([])
    client.post(reverse("delete_model"), {"model_name": "big"})
    assert not helper.folder.exists()


@pytest.mark.ac("MLX-296:AC4")
def test_the_whole_model_becomes_an_ordinary_one(helper):
    ask(helper)
    downloader.start_model_download("org/big", when_ready=lambda _folder: None)
    assert server_manager.get_downloaded_models() == ["big"] and files.partial_models() == []
    helper.asked.clear()
    assert ask(helper).status_code == 200 and not helper.asked  # Everything is there.
    assert files.kept_parts()["big"].rank == 1


def test_a_failed_download_is_said_to_the_main_mac(helper):
    helper.error = OSError("The network is off.")
    ask(helper)
    (download,) = helper.main.get("/state").json()["place"]["downloads"]
    assert (download["status"], download["error"]) == ("FAILED", "The network is off.")


@pytest.mark.parametrize(("change", "status"), [
    ({"repo_id": "../big"}, 422), ({"revision": "main"}, 422), ({"rank": 2}, 422), ({"parts": [1] * 9}, 422)])
def test_a_strange_order_is_refused(helper, change, status):
    assert ask(helper, **change).status_code == status and not helper.asked


@pytest.mark.parametrize("file", ["../secret.safetensors", "*.safetensors", "a/b.safetensors", "model.py", ""])
def test_a_file_with_a_strange_name_is_refused(helper, file):
    (helper.hub / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.layers.0.w": file}}))
    ask(helper)
    assert "does not say which file" in ModelDownload.objects.get().error_message and len(helper.asked) == 1


def test_a_file_that_hugging_face_does_not_have_is_told(helper):
    (helper.hub / "model-0.safetensors").unlink()
    ask(helper)
    assert "does not have model-0.safetensors" in ModelDownload.objects.get().error_message


def test_a_strange_mark_is_ignored(helper):
    for name, text in (("a", "{"), ("b", '{"parts": [1], "rank": 4}')):
        (helper.folder.parent / name).mkdir()
        (helper.folder.parent / name / ".nadir-part.json").write_text(text)
    assert files.kept_parts() == {}


# --- On the main Mac ---


@pytest.fixture()
def away(big, settings, monkeypatch):  # noqa: F811
    """The laptop has nothing of the model. ``away.asked`` holds the downloads that it was asked for."""
    big.there.delete()
    ModelDownload.objects.create(repo_id="org/big", local_path=str(Path(settings.MODELS_DIR) / "big"), status="COMPLETED")
    note = Path(settings.MODELS_DIR) / "big" / ".cache" / "huggingface" / "download" / "config.json.metadata"
    note.parent.mkdir(parents=True)
    note.write_text(f"{COMMIT}\nother\n1.0\n")
    big.asked = []
    monkeypatch.setattr(orders, "ask_files", lambda mac, wanted: big.asked.append((mac.name, wanted)))
    return big


def announce(big, **changes):  # noqa: F811
    """What the laptop says of itself."""
    MacLink.objects.update(place={**big.mac.place, **changes})


HAS_ITS_PART = {"big": {"parts": [53, 8], "rank": 1, "files": {"model-1.safetensors": 34 * 10**9}}}


@pytest.mark.ac("MLX-296:AC2")
@pytest.mark.ac("MLX-296:AC3")
def test_the_window_says_what_will_be_downloaded(away):
    text = shown(away)
    assert "MacBook Pro downloads its part first: 34 GB.</strong> It has 489 GB free on its disk." in text
    assert "Download and Share</button>" in text and "The model then starts by itself." in text


@pytest.mark.ac("MLX-296:AC1")
def test_the_click_downloads_then_the_model_starts_by_itself(away, monkeypatch):
    assert "The download of its part starts on MacBook Pro." in click(away)
    (name, wanted), = away.asked
    assert (name, wanted.model_dump()) == (
        "MacBook Pro", {"repo_id": "org/big", "revision": COMMIT, "parts": [53, 8], "rank": 1, "direct": False})
    text = shown(away)
    assert "Waits for MacBook Pro" in text and "MacBook Pro downloads its part.</strong> The model then starts by itself." in text
    assert "Downloads its part" in text and "does not answer" not in text and not away.started

    started = []
    monkeypatch.setattr(instance_watchdog, "restart_instance", lambda row, **_options: started.append(row.pk))
    away.row.refresh_from_db()
    instance_watchdog._attempt_auto_restart(away.row)
    assert not started
    announce(away, kept=HAS_ITS_PART)
    away.row.refresh_from_db()
    instance_watchdog._attempt_auto_restart(away.row)
    assert started == [away.row.pk]


@pytest.mark.ac("MLX-296:AC1")
def test_the_page_does_not_tell_a_failure_before_the_start(away):
    """The follow-up of the models takes up to half a minute to see that the files are there."""
    click(away)
    away.row.refresh_from_db()
    instance_watchdog._attempt_auto_restart(away.row)
    announce(away, kept=HAS_ITS_PART)
    text = shown(away)
    assert "Starting…" in text and "could not start" not in text and "Waits for" not in text
    InferenceInstance.objects.update(server_config={})
    assert "could not start" in shown(away)


@pytest.mark.ac("MLX-296:AC5")
def test_the_macs_wait_for_each_other_without_the_gpu(monkeypatch):
    """A large part takes long to prepare: macOS would stop the GPU program of the Mac that waits."""
    done = []
    monkeypatch.setitem(sys.modules, "mlx.core", SimpleNamespace(
        cpu="cpu", array=lambda _value: "one", eval=done.append, random=SimpleNamespace(state=[1]),
        distributed=SimpleNamespace(all_sum=lambda _value, stream: f"together on {stream}")))
    load = engine_shared._ready_together(lambda *given, **options: done.append((given, options)) or "model")
    assert load("folder", return_config=True) == "model"
    assert done == [(("folder",), {"return_config": True}), 2, "together on cpu"]


def test_the_log_tells_why_a_road_closed(capsys):
    class Cut:
        async def read(self, _size):
            raise TimeoutError("Operation timed out")

    asyncio.run(tunnel._copy(Cut(), None))
    assert "The road between the Macs closed: Operation timed out" in capsys.readouterr().err


@pytest.mark.ac("MLX-296:AC3")
def test_nothing_is_downloaded_if_the_window_did_not_say_it(away):
    assert "Look at the parts again." in click(away, downloads="0")
    assert not away.asked and InferenceInstance.objects.get().shared == {}


@pytest.mark.ac("MLX-296:AC3")
def test_the_last_cut_is_kept_when_its_files_are_there(away):
    """More memory would give another cut, and another download: nothing is asked for."""
    kept = {"big": {"parts": [52, 9], "rank": 1, "files": {"model-1.safetensors": 34 * 10**9}}}
    announce(away, kept=kept)
    text = shown(away)
    assert 'name="layers" value="52,9"' in text and 'name="downloads" value="0"' in text
    assert "downloads its part first" not in text and "Share and Start</button>" in text
    away.room = 193  # Too small for the 52 layers: a new cut, and the window says what it needs.
    text = shown(away)
    assert 'value="52,9"' not in text and "MacBook Pro downloads its part first: 170 GB" in text


@pytest.mark.parametrize("kept", [
    {"parts": [53, 7], "rank": 1}, {"parts": [40, 13, 8], "rank": 1}, {"parts": [52, 9], "rank": 1, "files": {"model-1.safetensors": 1}}])
def test_a_former_cut_that_cannot_be_used_is_forgotten(away, kept):
    announce(away, kept={"big": kept})
    assert 'name="layers" value="53,8"' in shown(away)


@pytest.mark.ac("MLX-296:AC3")
def test_lost_files_are_told_and_downloaded_again(away):
    click(away)
    announce(away, downloads=[{"repo_id": "org/big", "status": "FAILED", "error": "The network is off."}])
    text = shown(away)
    assert "MacBook Pro does not have all the files of its part.</strong> 34 GB to download." in text
    assert "The network is off." in text and "Does not have its files" in text
    address = reverse("macs_download_part", args=[away.row.pk])
    assert address in text
    assert "starts on MacBook Pro" in away.page.post(address, follow=True).content.decode() and len(away.asked) == 2
    announce(away, kept=HAS_ITS_PART)
    assert "Nothing is missing." in away.page.post(address, follow=True).content.decode() and len(away.asked) == 2


@pytest.mark.parametrize("error", [LinkError("MacBook Pro: No."), ValueError("No.")])
def test_a_refused_download_shares_nothing(away, monkeypatch, error):
    def refuse(*_given):
        raise error

    monkeypatch.setattr(orders, "ask_files", refuse)
    assert "No." in click(away) and InferenceInstance.objects.get().shared == {}
    InferenceInstance.objects.update(shared={"parts": [53, 8], "macs": [away.mac.pk]})
    assert "No." in away.page.post(reverse("macs_download_part", args=[away.row.pk]), follow=True).content.decode()


def test_a_manual_model_waits_for_the_user(away):
    InferenceInstance.objects.update(server_config={"ops": {"lifecycle_mode": "manual"}})
    assert "Then turn on the model" in shown(away)
    click(away)
    away.row.refresh_from_db()
    assert (away.row.status, away.row.desired_state, away.row.shared["parts"]) == ("STOPPED", "stopped", [53, 8])


@pytest.mark.parametrize(("change", "said"), [
    ({"free_disk": 20 * 10**9}, "MacBook Pro has no place for its part: 34 GB to download, 20 GB free on its disk."),
    ({"version": "0.8.7"}, "MacBook Pro needs the same version of Nadir as this Mac first."),
])
def test_the_page_says_what_prevents_it(away, change, said):
    announce(away, **change)
    text = shown(away)
    assert said in text and "Share Between Macs…" not in text


def test_a_model_that_came_in_another_way_is_installed_whole(away):
    ModelDownload.objects.all().delete()
    text = shown(away)
    assert "MacBook Pro does not have the files yet" in text and "Add to MacBook Pro…" in text
    with pytest.raises(ValueError, match="does not know where big comes from"):
        shared.ask_files("big", [53, 8], 1, away.mac)


def test_a_model_without_the_place_of_its_layers_cannot_be_shared(away, settings):
    (Path(settings.MODELS_DIR) / "big" / "model.safetensors.index.json").unlink()
    offer._weights.cache_clear()
    assert "Nadir cannot share this kind of model" in shown(away)


def test_the_version_is_the_last_one_when_it_is_not_known(away, settings):
    note = Path(settings.MODELS_DIR) / "big" / ".cache" / "huggingface" / "download" / "config.json.metadata"
    note.write_text("strange")
    assert files.origin_of("big") == ("org/big", "")
    note.unlink()
    assert files.origin_of("big") == ("org/big", "")
