"""MLX-297: two Macs with a direct cable (RDMA) work together on each layer, when both allow it and it is faster."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from django.urls import reverse

from orchestrator.macs import links, offer, orders, part, place, rdma, shared, split
from orchestrator.models import MacLink
from orchestrator.tests.test_share_button_mlx295 import GB, big, click, shown  # noqa: F401
from orchestrator.tests.test_shared_part_mlx293 import Input, helper, job_of, wish  # noqa: F401
from orchestrator.tests.test_shared_part_mlx293 import shared as small  # noqa: F401
from orchestrator.tests.test_shared_part_mlx293 import own_certificate, secret_store

pytestmark = [pytest.mark.ticket("MLX-297"), pytest.mark.django_db(transaction=True)]

SAID = "hca_id:\trdma_en2\n\tport:\t1\n\t\tstate:\t\t\tPORT_DOWN (1)\nhca_id:\trdma_en3\n\t\tstate:\t\t\tPORT_ACTIVE (4)\n"


@pytest.fixture()
def cable(monkeypatch):
    """What macOS says of this Mac: RDMA is on, and a cable on en3 has an address."""
    cable = SimpleNamespace(status="enabled\n", ports=SAID, address="10.97.0.1")

    def run(command, **_options):
        return SimpleNamespace(stdout=cable.status if command[0] == "/usr/bin/rdma_ctl" else cable.ports)

    monkeypatch.setattr(rdma, "subprocess", SimpleNamespace(run=run, SubprocessError=subprocess.SubprocessError))
    monkeypatch.setattr(rdma, "psutil", SimpleNamespace(net_if_addrs=lambda: {"en3": [
        SimpleNamespace(family=socket.AF_INET, address=cable.address, netmask="255.255.255.252")] if cable.address else []}))
    return cable


@pytest.fixture()
def near(big, cable, monkeypatch):  # noqa: F811
    """A second Mac like this one, on the same cable. Both allow it."""
    monkeypatch.setattr(split, "can_work_together", lambda _config: True)
    big.mac.is_direct = True
    big.mac.place |= {"chip": "Apple M5 Ultra", "room": 180 * GB, "speed": 800 * 10**9, "rdma": {"rdma_en4": "10.97.0.2/30"}}
    big.mac.save()
    return big


# --- What macOS says ---


@pytest.mark.ac("MLX-297:AC5")
def test_it_says_what_is_missing(cable):
    assert (rdma.ready(), rdma.missing()) == ({"rdma_en3": "10.97.0.1/30"}, "")
    cable.address = ""
    assert (rdma.ready(), rdma.missing()) == ({}, rdma.NO_ADDRESS)
    cable.ports = SAID.replace("ACTIVE", "DOWN")
    assert rdma.missing() == rdma.NO_CABLE
    cable.status = "disabled\n"
    assert rdma.missing() == rdma.OFF


@pytest.mark.ac("MLX-297:AC5")
def test_a_macos_without_rdma(monkeypatch):
    def run(*_given, **_options):
        raise FileNotFoundError

    monkeypatch.setattr(rdma.subprocess, "run", run)
    assert (rdma.ready(), rdma.missing()) == ({}, rdma.OFF)


@pytest.mark.ac("MLX-297:AC4")
def test_the_two_ends_of_a_cable_are_on_the_same_network(cable):
    link = MacLink(is_direct=True, place={"rdma": {"rdma_en1": "10.98.0.2/30", "rdma_en5": "10.97.0.2/30"}})
    assert rdma.road_to(link) == rdma.Road("rdma_en3", "rdma_en5", "10.97.0.2")
    link.place = {"rdma": {"rdma_en1": "10.98.0.2/30"}}
    assert rdma.road_to(link) is None
    assert rdma.road_to(MacLink(is_direct=True)) is None


@pytest.mark.ac("MLX-297:AC4")
def test_an_address_that_is_not_one_is_refused():
    with pytest.raises(ValueError, match="rdma_en1"):
        place.Place(rdma={"rdma_en1": "somewhere"})


# --- The permission ---


@pytest.mark.ac("MLX-297:AC3")
def test_each_mac_decides_and_it_is_off_by_default(big, cable, monkeypatch):  # noqa: F811
    monkeypatch.setattr(links, "read_state", lambda _link: {"version": "1"})
    page, address = reverse("settings_macs"), reverse("settings_macs_direct", args=[big.mac.pk])
    text = big.page.get(page).content.decode()
    assert "It is not encrypted:" in text and 'aria-checked="false" aria-label="Direct cable with MacBook Pro"' in text
    assert "Not used" not in text

    cable.address = ""
    MacLink.objects.update(place={**big.mac.place, "no_rdma": "it does not allow it yet"})
    text = big.page.post(address, {"is_direct": "yes"}, follow=True).content.decode()
    assert 'aria-checked="true" aria-label="Direct cable with MacBook Pro"' in text
    assert f"This Mac: {rdma.NO_ADDRESS}." in text and "MacBook Pro: it does not allow it yet." in text

    big.page.post(address, {"is_direct": "no"})
    big.mac.refresh_from_db()
    assert big.mac.is_direct is False


@pytest.mark.ac("MLX-297:AC3")
def test_only_an_administrator_allows_it(big, django_user_model):  # noqa: F811
    big.page.force_login(django_user_model.objects.create_user("someone"))
    big.page.post(reverse("settings_macs_direct", args=[big.mac.pk]), {"is_direct": "yes"})
    big.mac.refresh_from_db()
    assert big.mac.is_direct is False


@pytest.mark.ac("MLX-297:AC3")
def test_a_helper_tells_its_ports_only_when_it_allows_it(helper, cable):  # noqa: F811
    def said():
        return place.Place.model_validate(helper.get("/state").json()["place"])

    assert (said().rdma, said().no_rdma) == ({}, "it does not allow it yet")
    MacLink.objects.update(is_direct=True)
    assert (said().rdma, said().no_rdma) == ({"rdma_en3": "10.97.0.1/30"}, "")


@pytest.mark.ac("MLX-297:AC3")
def test_a_helper_that_does_not_allow_it_refuses(helper, small, cable):  # noqa: F811
    asked = wish(small.row, direct=True, port="rdma_en3")
    answer = helper.post("/parts", json=asked)
    assert answer.status_code == 409 and "this Mac does not allow it" in answer.json()["detail"]
    MacLink.objects.update(is_direct=True)
    assert "cannot be used" in helper.post("/parts", json=asked | {"port": "rdma_en9"}).json()["detail"]

    assert helper.post("/parts", json=asked).status_code == 200
    job = job_of(small.row)
    assert job.rdma == "rdma_en3" and "--pipeline" not in job.command and job.command[-2:] == ["--parts", "3,1"]


# --- The choice ---


@pytest.mark.ac("MLX-297:AC4")
def test_two_equal_macs_work_together(near):
    text = shown(near)
    assert "Both Macs work together on each layer, half of the model each." in text
    assert "Linked by the direct cable (RDMA), that is not encrypted." in text and "Half of each layer" in text
    click(near)
    near.row.refresh_from_db()
    assert near.row.shared["parts"] == [31, 30] and near.row.shared["direct"] is True and near.started
    assert "Half of each layer" in shown(near)


@pytest.mark.ac("MLX-297:AC4")
@pytest.mark.ac("MLX-297:AC7")
@pytest.mark.parametrize("change", ["not allowed", "no cable", "other chip", "slow", "small", "one way only", "no disk"])
def test_otherwise_the_macs_work_one_after_the_other(near, cable, monkeypatch, change):
    if change == "not allowed":
        near.mac.is_direct = False
    elif change == "no cable":
        cable.ports = ""
    elif change == "other chip":
        near.mac.place |= {"chip": "Apple M4 Max"}
    elif change in ("slow", "small"):
        near.mac.place |= {"speed": 10**11} if change == "slow" else {"room": 60 * GB}
    elif change == "one way only":
        monkeypatch.setattr(split, "can_work_together", lambda _config: False)
    else:  # Its part of the layers is there, not the rest.
        monkeypatch.setattr(offer, "to_download", lambda *given: 10**15 if given[-1] else 0)
    near.mac.save()
    text = shown(near)
    assert "Share Between Macs…" in text and "work together on each layer" not in text
    click(near)
    near.row.refresh_from_db()
    assert "direct" not in near.row.shared and near.started


@pytest.mark.ac("MLX-297:AC4")
def test_the_window_must_still_be_true(near, cable):
    assert "has changed" in click(near, direct="no") and not near.started


@pytest.mark.ac("MLX-297:AC4")
def test_the_time_of_a_word():
    weights = split.Weights((10**9,) * 10, 0, experts=5 * 10**9)
    apart = split.seconds_apart(weights, [10**12, 10**12], [5, 5], 1)
    assert apart == pytest.approx(0.01)
    assert split.seconds_together(weights, [10**12, 10**12], 1) == pytest.approx(0.005 + 10 * 80e-6)
    assert split.seconds_together(weights, [10**12, 10**11], 1) > apart  # The slow one decides.


@pytest.mark.ac("MLX-297:AC4")
@pytest.mark.parametrize(("config", "read"), [
    ({}, 1), ({"num_experts": 100, "num_experts_per_tok": 10}, 0.55),
    ({"text_config": {"n_routed_experts": 10, "num_experts_per_tok": 10}}, 1),
])
def test_only_some_experts_are_read_for_a_word(config, read):
    assert offer._read_for_a_word(config, split.Weights((50, 50), 0, experts=50)) == pytest.approx(read)


@pytest.mark.ac("MLX-297:AC4")
def test_each_mac_needs_every_file(small):  # noqa: F811
    folder = small.folder
    names = {f"model.layers.{n}.mlp.experts.w": f"{n}.safetensors" for n in range(4)}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
    assert split.files_of_part(folder, [3, 1], 1) == {"0.safetensors"}
    assert split.files_of_part(folder, [3, 1], 1, direct=True) == set(names.values())


# --- The start ---


@pytest.fixture()
def launched(near, monkeypatch, tmp_path):
    """What the main Mac asks and starts."""
    asked = []
    monkeypatch.setattr(orders, "ask_part", lambda mac, wanted: asked.append(wanted) or 41)
    monkeypatch.setattr(shared, "part_command", lambda *given: (["engine", str(given[-1])], dict(os.environ)))
    monkeypatch.setattr(shared, "part_fingerprint", lambda *_given: "files")
    monkeypatch.setattr(shared, "subprocess", SimpleNamespace(
        PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL, Popen=lambda _command, **options: subprocess.Popen(
            [sys.executable, "-c", "import sys; open('job', 'w').write(sys.stdin.read())"], cwd=tmp_path, **options)))
    near.row.shared = {"parts": [31, 30], "macs": [near.mac.pk], "mode": "TEXT", "direct": True}

    def launch():
        with (tmp_path / "log").open("w") as log:
            assert shared.launch(near.row, log).wait(20) == 0
        return asked[-1], part.Job.model_validate_json((tmp_path / "job").read_text())

    return launch


@pytest.mark.ac("MLX-297:AC4")
@pytest.mark.ac("MLX-297:AC6")
def test_the_road_takes_the_cable(launched):
    """So a cable that is removed ends it."""
    wanted, job = launched()
    assert (wanted.direct, wanted.port) == (True, "rdma_en4")
    assert (job.rdma, job.helpers[0].host, job.command) == ("rdma_en3", "10.97.0.2", ["engine", "True"])


@pytest.mark.ac("MLX-297:AC4")
def test_without_the_cable_the_same_parts_work_one_after_the_other(launched, cable):
    cable.ports = ""
    wanted, job = launched()
    assert (wanted.direct, wanted.port, wanted.parts) == (False, "", [31, 30])
    assert (job.rdma, job.helpers[0].host, job.command) == ("", "10.0.0.2", ["engine", "False"])


# --- The program of a part ---

# In place of mlx: the second engine calls the first one, and both keep this road.
ENGINE = """
import json, os, socket, time
rank, ports = int(os.environ["MLX_RANK"]), json.load(open(os.environ["MLX_IBV_DEVICES"]))
host, port = os.environ["MLX_JACCL_COORDINATOR"].split(":")
if rank: road = socket.create_connection((host, int(port))); road.sendall(b"!")
else: road = socket.create_server((host, int(port))).accept()[0]; road.recv(1)
print(ports[rank][1 - rank], os.environ["MLX_METAL_FAST_SYNCH"], "MLX_HOSTFILE" in os.environ, flush=True)
while not os.path.exists(f"stop-{rank}"): time.sleep(0.02)
"""


@pytest.mark.ac("MLX-297:AC6")
@pytest.mark.parametrize("stopped", [0, 1])
def test_an_engine_that_stops_ends_the_other(settings, tmp_path, monkeypatch, stopped):
    """mlx waits for ever for the engine that is gone: the end of the road stops it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(secret_store.LINK_KEY_NAME, "test-password")

    def be(rank):
        settings.NADIR_HOME = tmp_path / str(rank)
        return own_certificate()

    certificates = [be(0), be(1)]
    logs = [tmp_path / f"{rank}.log" for rank in range(2)]

    def job(rank, **more):
        return part.Job(
            command=[sys.executable, "-c", ENGINE], log=str(logs[rank]), rank=rank, macs=2, rdma=f"rdma_en{rank}", **more)

    async def _run():
        port = asyncio.get_running_loop().create_future()
        programs = [asyncio.create_task(part.run(job(1, main=certificates[0]), Input(), port.set_result))]
        there = part.Helper(host="127.0.0.1", port=await asyncio.wait_for(port, 20), certificate=certificates[1])
        be(0)
        programs.append(asyncio.create_task(part.run(job(0, helpers=[there]), Input(), lambda _port: None)))
        while not all(log.exists() and "False" in log.read_text() for log in logs) and not any(map(asyncio.Task.done, programs)):
            await asyncio.sleep(0.02)
        Path(f"stop-{stopped}").touch()
        await asyncio.wait_for(asyncio.gather(*programs), 20)

    asyncio.run(_run())
    assert [log.read_text().split()[:3] for log in logs] == [[f"rdma_en{rank}", "1", "False"] for rank in range(2)]
