"""MLX-293: the second Mac starts and stops its part of a shared model, when the main Mac asks."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from mlx_orchestrator.version import nadir_version
from orchestrator import gpu_memory, secret_store, server_manager
from orchestrator.macs import engines, files, links, load, orders, part, parts, place, server, split
from orchestrator.macs.identity import LinkError, own_certificate
from orchestrator.mac_model_fit import memory_speed
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.tests.company import model

pytestmark = [pytest.mark.ticket("MLX-293"), pytest.mark.django_db(transaction=True)]

GB = 1000**3
# In place of the program of the part: it tells its port, then waits for the end of its input.
PROGRAM = "import sys; print(sys.stdin.readline(), file=sys.stderr, flush=True); print(4321, flush=True); sys.stdin.read()"


@pytest.fixture()
def helper():
    """This program is a helper that gave its permission. The client is its main Mac."""
    link = MacLink.objects.create(role=MacLink.MAIN, name="Studio", address="a", port=1, certificate="main", may_manage=True)
    with TestClient(server.create_app(link.pk), raise_server_exceptions=False) as main:
        yield main
    parts.stop_all()


@pytest.fixture()
def shared(settings, tmp_path, monkeypatch):
    """A model of 4 layers of 10 bytes, that every Mac has. Its program does nothing."""
    settings.MODELS_DIR, settings.LOGS_DIR = str(tmp_path / "models"), str(tmp_path / "logs")
    folder = tmp_path / "models" / "big"
    folder.mkdir(parents=True)
    names = {f"model.layers.{n}.w": "model.safetensors" for n in range(4)}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
    header = {f"model.layers.{n}.w": {"dtype": "U8", "shape": [10], "data_offsets": [10 * n, 10 * n + 10]} for n in range(4)}
    text = json.dumps(header).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + bytes(40))
    (folder / "config.json").write_text('{"model_type": "qwen3"}')
    monkeypatch.setattr(gpu_memory, "gpu_limit_bytes", lambda: 100)
    monkeypatch.setattr(gpu_memory, "_need", lambda *_given: 0)
    monkeypatch.setattr(server_manager, "_prepare_model_for_launch", lambda *_given: None)
    monkeypatch.setattr(parts, "subprocess", SimpleNamespace(
        PIPE=subprocess.PIPE, TimeoutExpired=subprocess.TimeoutExpired,
        Popen=lambda _command, **options: subprocess.Popen([sys.executable, "-c", PROGRAM], **options),
    ))
    return SimpleNamespace(folder=folder, row=model("big"))


def wish(row, **changes):
    return {
        "model": row.model_name, "parts": [3, 1], "rank": 1, "files": engines.part_fingerprint(row.model_name, [3, 1], 1),
        "version": nadir_version(),
        "config": parts.settings_for_all({"model_id": "big", "advanced": {"prefill_step_size": 512}}), **changes,
    }


def job_of(row):
    return part.Job.model_validate_json(parts.log_of(row.model_name).read_text())


@pytest.mark.ac("MLX-293:AC1")
def test_the_helper_tells_its_free_memory_and_its_speed(helper, monkeypatch):
    monkeypatch.setattr(place, "gpu_room_bytes", lambda: 40 * GB + 5)
    monkeypatch.setattr(place, "load_mac_hardware_profile", lambda: SimpleNamespace(
        chip_label="Apple M4 Max", total_ram_bytes=48 * GB, gpu_limit_bytes=40 * GB))
    said = place.Place.model_validate(helper.get("/state").json()["place"])

    assert (said.room, said.speed) == (40 * GB, 546 * GB)
    assert memory_speed("Apple M9 Ultra") == 800 * GB and memory_speed("Intel") is None  # A new chip counts as the last known one.


@pytest.mark.ac("MLX-293:AC2")
def test_the_main_mac_starts_and_stops_a_part(helper, shared):
    row = shared.row
    answer = helper.post("/parts", json=wish(row))
    assert answer.json() == {"done": True, "port": 4321}
    program = parts._running["big"].program
    assert (gpu_memory.held_for_others(), gpu_memory.gpu_room_bytes(), load.my_load()["used"] >= 10) == (
        [{"model": "big", "layers": 1, "of": 4, "size": 10}], 90, True)
    job = job_of(row)
    assert (job.rank, job.macs, job.main, job.helpers) == (1, 2, "main", [])
    line = " ".join(job.command)
    assert line.endswith("--pipeline --parts 3,1") and "--host 127.0.0.1" in line and "--prefill-step-size 512" in line

    assert helper.post("/parts/stop", json={"model": "big"}).json() == {"done": True, "problem": ""}
    assert program.poll() is not None and gpu_memory.held_for_others() == []
    assert helper.post("/parts/stop", json={"model": "big"}).status_code == 200  # Already over: nothing to do.


@pytest.mark.ac("MLX-293:AC2")
def test_a_new_start_replaces_the_former_part(helper, shared):
    address = "/parts"
    helper.post(address, json=wish(shared.row))
    former = parts._running["big"].program
    assert helper.post(address, json=wish(shared.row, parts=[2, 2])).status_code == 200
    assert former.poll() is not None and gpu_memory.held_for_others()[0]["size"] == 20


@pytest.mark.ac("MLX-293:AC2")
def test_nothing_starts_without_the_permission(helper, shared):
    MacLink.objects.update(may_manage=False)
    for address in ("/parts", "/parts/stop", "/parts/files"):
        assert helper.post(address, json=wish(shared.row)).status_code == 403
    assert not parts._running


@pytest.mark.ac("MLX-293:AC3")
@pytest.mark.parametrize(("setting", "said"), [
    ({"trust_remote_code": True}, "Allow the code of the model"), ({"host": "0.0.0.0"}, "Direct access"),
    ({"advanced": {"adapter_path": "/etc"}}, "adapter_path"), ({"advanced": {"draft_model": "org/model"}}, "draft_model"),
])
def test_the_order_opens_nothing_on_the_helper(helper, shared, setting, said):
    answer = helper.post("/parts", json=wish(shared.row, config=setting))
    assert answer.status_code == 409 and said in answer.json()["detail"]
    assert not parts._running


@pytest.mark.ac("MLX-293:AC3")
def test_a_model_with_its_own_code_is_refused_even_if_the_helper_allowed_it(helper, shared):
    InferenceInstance.objects.update(server_config={"trust_remote_code": True})
    (shared.folder / "config.json").write_text('{"model_type": "qwen3", "model_file": "code.py"}')
    answer = helper.post("/parts", json=wish(shared.row))
    assert (answer.status_code, answer.json()["detail"]) == (409, "A model that needs its own Python code cannot be shared.")
    command, _env = server_manager.part_command("big", 11400, {"trust_remote_code": True, "host": "0.0.0.0"}, [3, 1])
    assert "--trust-remote-code" not in command and "0.0.0.0" not in command


@pytest.mark.ac("MLX-293:AC6")
@pytest.mark.parametrize(("change", "said"), [
    ({"files": "other"}, "the same files"), ({"files": ""}, "the same files"),
    ({"version": "0.0.1"}, "the same version of Nadir"), ({"parts": [3, 2]}, "has 4 layers"), ({"model": "small"}, "the same files"),
])
def test_two_macs_that_differ_do_not_share(helper, shared, change, said):
    answer = helper.post("/parts", json=wish(shared.row, **change))
    assert answer.status_code == 409 and said in answer.json()["detail"]
    assert not parts._running


def test_a_part_that_is_too_large_is_refused(helper, shared, monkeypatch):
    monkeypatch.setattr(parts, "gpu_room_bytes", lambda: 9)
    answer = helper.post("/parts", json=wish(shared.row))
    assert answer.status_code == 409 and "Its part needs" in answer.json()["detail"]


@pytest.mark.parametrize("change", [{"rank": 2}, {"rank": 0}, {"parts": [4]}, {"parts": [4, 0]}])
def test_a_part_that_does_not_exist_is_refused(helper, shared, change):
    assert helper.post("/parts", json=wish(shared.row, **change)).status_code == 422


def test_a_program_that_does_not_start_is_said(helper, shared, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "PROGRAM", "raise SystemExit")
    answer = helper.post("/parts", json=wish(shared.row))
    assert answer.status_code == 409 and "did not start" in answer.json()["detail"]
    assert not parts._running


def test_a_program_that_does_not_stop_is_killed(helper, shared, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "PROGRAM", PROGRAM + "; import time; time.sleep(60)")
    monkeypatch.setattr(parts, "_SECONDS_TO_STOP", 0.1)
    helper.post("/parts", json=wish(shared.row))
    program = parts._running["big"].program
    parts.stop_all()
    assert program.returncode == -9


def test_the_first_layers_are_for_the_last_mac():
    weights = split.Weights(layers=(1, 2, 4, 8), shared=100)
    assert [split.part_bytes(weights, [1, 2, 1], rank) for rank in range(3)] == [108, 106, 101]


def test_a_part_without_a_link_is_refused(shared):
    with pytest.raises(ValueError, match="link has ended"):
        orders.run_part(parts.Part(**wish(shared.row)))


def test_the_macs_use_the_same_settings(monkeypatch):
    """The memory of each Mac must not decide: the engines would no longer be in step."""
    config = {
        "host": "0.0.0.0", "trust_remote_code": True, "temperature": 0.5,
        "advanced": {"decode_concurrency": 4, "prompt_cache_bytes": 9, "draft_model": "small", "adapter_path": "a"},
    }
    said = parts.settings_for_all(config)
    size = said["advanced"].pop("prompt_cache_size")
    assert said == {"temperature": 0.5, "advanced": {"decode_concurrency": 4}} and size > 0
    assert parts.settings_for_all({"advanced": {"prompt_cache_size": 3}})["advanced"] == {"prompt_cache_size": 3}


# --- On the main Mac ---


@pytest.fixture()
def there(monkeypatch):
    """A helper, that gives ``there.answer``."""
    mac = MacLink.objects.create(role=MacLink.HELPER, name="Laptop", address="a", port=1, certificate="x", may_manage=True)
    there = SimpleNamespace(mac=mac, answer=httpx.Response(200, json={"done": True, "port": 4321}), asked=[])

    def reply(request):
        there.asked.append((request.url.path, json.loads(request.content) if request.content else None))
        return there.answer

    monkeypatch.setattr(links, "client", lambda _link: httpx.Client(transport=httpx.MockTransport(reply), base_url="https://mac"))
    return there


@pytest.mark.ac("MLX-293:AC2")
def test_the_main_mac_asks(there):
    asked = parts.Part(parts=[3, 1], rank=1, model="big", files="f", version="1", config={})
    assert orders.ask_part(there.mac, asked) == 4321
    orders.ask_end_of_part(there.mac, "big")
    wanted = files.Wanted(parts=[3, 1], rank=1, repo_id="org/big")
    orders.ask_files(there.mac, wanted)
    assert there.asked == [("/parts", asked.model_dump()), ("/parts/stop", {"model": "big"}),
                           ("/parts/files", wanted.model_dump())]
    there.answer = httpx.Response(200, json={"port": 0})
    with pytest.raises(LinkError, match="cannot be read"):
        orders.ask_part(there.mac, asked)
    there.answer = httpx.Response(409, json={"detail": "No."})
    with pytest.raises(orders.Refused, match="Laptop: No."):
        orders.ask_part(there.mac, asked)


# --- The program of a part ---

# In place of mlx: each engine sends its number to the next one, and writes the one that it receives.
ENGINE = """
import json, os, socket, time
rank, hosts = int(os.environ["MLX_RANK"]), json.load(open(os.environ["MLX_HOSTFILE"]))
def place(n): host, port = hosts[n % len(hosts)][0].split(":"); return host, int(port)
door = socket.create_server(place(rank))
after = socket.create_connection(place(rank + 1)); after.sendall(b"%d" % rank)
before, _ = door.accept()
print("received", before.recv(1).decode(), "on", place(rank)[0], flush=True)
while not os.path.exists(f"stop-{rank}"): time.sleep(0.02)
"""


class Input:
    """The input of a program: Nadir closes it."""

    def __init__(self):
        self.closed = threading.Event()

    def read(self):
        self.closed.wait(30)


@pytest.fixture()
def macs(settings, tmp_path, monkeypatch):
    """Three Macs in this program. ``macs(act)`` runs the parts, then ``act``, and gives what each engine wrote."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(secret_store.LINK_KEY_NAME, "test-password")

    def be(rank):
        settings.NADIR_HOME = tmp_path / str(rank)
        return own_certificate()

    certificates = [be(rank) for rank in range(3)]

    async def _run(act):
        inputs, programs, helpers = [Input() for _ in range(3)], [], []

        def job(rank, **more):
            return part.Job(command=[sys.executable, "-c", ENGINE], log=str(tmp_path / f"{rank}.log"), rank=rank, macs=3, **more)

        for rank in (1, 2):
            be(rank)
            port = asyncio.get_running_loop().create_future()
            programs.append(asyncio.create_task(part.run(job(rank, main=certificates[0]), inputs[rank], port.set_result)))
            helpers.append(part.Helper(host="127.0.0.1", port=await asyncio.wait_for(port, 20), certificate=certificates[rank]))
        be(0)
        programs.append(asyncio.create_task(part.run(job(0, helpers=helpers), inputs[0], lambda _port: None)))
        logs = [tmp_path / f"{rank}.log" for rank in range(3)]

        def is_ring():
            return all(log.exists() and "received" in log.read_text() for log in logs)

        while not is_ring() and not any(program.done() for program in programs):  # One that fails never makes the ring.
            await asyncio.sleep(0.02)
        was_ring = is_ring()
        act(inputs)
        await asyncio.wait_for(asyncio.gather(*programs), 20)
        for given in inputs:
            given.closed.set()
        assert was_ring, [log.read_text() for log in logs]
        return [log.read_text().split() for log in logs]

    return lambda act: asyncio.run(_run(act))


@pytest.mark.ac("MLX-293:AC4")
@pytest.mark.ac("MLX-293:AC5")
@pytest.mark.parametrize("stopped", [0, 1])
def test_the_engines_form_a_ring_and_end_together(macs, tmp_path, stopped):
    """One engine stops: all the programs end, on the main Mac and on the helpers."""
    assert macs(lambda _inputs: (tmp_path / f"stop-{stopped}").touch()) == [["received", before, "on", "127.0.0.1"] for before in "201"]


@pytest.mark.ac("MLX-293:AC5")
@pytest.mark.parametrize("stop", [lambda _inputs: os.kill(os.getpid(), signal.SIGTERM), lambda inputs: inputs[2].closed.set()])
def test_when_nadir_stops_on_one_mac_every_engine_stops(macs, stop):
    """The main Mac stops its part like its other models. A helper closes the input of its own."""
    macs(stop)


@pytest.mark.ac("MLX-293:AC4")
def test_a_port_that_another_program_uses_is_not_chosen(monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as door:
        used, free = door.getsockname()[1], part._free_port()
        assert free in part._PORTS
        monkeypatch.setattr(part.random, "sample", lambda _ports, _count: [used, free])
        assert part._free_port() == free
        monkeypatch.setattr(part.random, "sample", lambda _ports, _count: [used])
        with pytest.raises(RuntimeError, match="No free port"):
            part._free_port()


def test_an_engine_that_does_not_stop_is_killed(monkeypatch):
    monkeypatch.setattr(part, "_SECONDS_TO_STOP", 0.2)

    async def _run():
        engine = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import signal, time; signal.signal(15, signal.SIG_IGN); print(1, flush=True); time.sleep(60)",
            stdout=asyncio.subprocess.PIPE)
        await engine.stdout.readline()
        await part._stop(engine)
        return engine.returncode

    assert asyncio.run(_run()) == -9


def test_the_program_reads_its_job(monkeypatch, capsys):
    done = []

    async def run(job, _orders, tell):
        tell(4321)
        done.append(job.rank)

    job = part.Job(command=["x"], log="l", rank=1, macs=2, main="c")
    monkeypatch.setattr(part, "run", run)
    monkeypatch.setattr(part.sys, "stdin", SimpleNamespace(readline=job.model_dump_json))
    monkeypatch.setattr(part.os, "_exit", done.append)
    part.main()
    assert done == [1, 0] and capsys.readouterr().out == "4321\n"
