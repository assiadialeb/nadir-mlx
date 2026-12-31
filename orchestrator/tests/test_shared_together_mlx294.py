"""MLX-294: the Macs that share a model start, stop and start again together."""

from __future__ import annotations

import asyncio
import signal
import ssl
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from django.utils import timezone

from orchestrator import (
    gpu_memory,
    instance_health,
    instance_watchdog,
    instance_warmup,
    memory_pressure,
    model_rows,
    server_manager,
)
from orchestrator.gateway.selectors import engines_of
from orchestrator.lifecycle_services import ensure_instance_ready
from orchestrator.macs import engines, orders, part, parts, shared, tunnel
from orchestrator.macs.identity import LinkError
from orchestrator.models import InferenceInstance, MacLink
from orchestrator.start_failure import explain
from orchestrator.tests.company import ADMIN, CHAT, app, free_port, model, started, upstream  # noqa: F401

pytestmark = [pytest.mark.ticket("MLX-294"), pytest.mark.django_db(transaction=True)]

# In place of the program of the part on the main Mac: it writes its job, then works until it is stopped.
PROGRAM = "import sys, time; open('job', 'w').write(sys.stdin.read()); time.sleep(60)"


@pytest.fixture()
def big(settings, tmp_path, monkeypatch):
    """A model shared by this Mac, a laptop and a mini. ``big.says[name]`` is what a Mac answers: a port, or an error."""
    settings.MODELS_DIR, settings.LOGS_DIR = str(tmp_path / "models"), str(tmp_path / "logs")
    (tmp_path / "models" / "big").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    macs = [
        MacLink.objects.create(
            role=MacLink.HELPER, name=name, address=name.lower(), port=1, certificate=name, is_here=True, may_manage=True)
        for name in ("Mini", "Laptop")
    ]
    row = model("big", status="STOPPED", advanced={"prefill_step_size": 512})
    row.port = free_port()  # Nobody listens there: only its number is used.
    monkeypatch.setattr(server_manager, "is_port_free", lambda _port: True)
    row.shared = {"parts": [4, 2, 1], "macs": [macs[1].pk, macs[0].pk]}
    row.save()
    for number, mac in enumerate(macs):
        InferenceInstance.anywhere.create(
            mac=mac, model_name="big", port=0, same_as=row, status="STOPPED", elsewhere={"id": number, "facts": {"places": 1, "files": "files", "template": "template"}})
    big = SimpleNamespace(row=row, macs=macs, asked=[], ended=[], says={"Laptop": 41, "Mini": 42}, why={}, answers=True, log=None)

    def ask_part(mac, asked):
        big.asked.append((mac.name, asked))
        if isinstance(said := big.says[mac.name], Exception):
            raise said
        return said

    def ask_end(mac, _model):
        big.ended.append(mac.name)
        if isinstance(said := big.why.get(mac.name, ""), Exception):
            raise said
        return said

    monkeypatch.setattr(orders, "ask_part", ask_part)
    monkeypatch.setattr(orders, "ask_end_of_part", ask_end)
    monkeypatch.setattr(shared, "part_command", lambda *_given: (["engine"], {}))
    monkeypatch.setattr(engines, "fingerprints", lambda _row: ("files", "template"))
    monkeypatch.setattr(shared, "part_fingerprint", lambda _model, layers, rank, _direct: f"files of {layers[rank]}")
    monkeypatch.setattr(shared, "subprocess", SimpleNamespace(
        PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL,
        Popen=lambda command, **options: subprocess.Popen([sys.executable, "-c", PROGRAM, *command[1:]], **options),
    ))
    monkeypatch.setattr(server_manager, "_validated_model_path", lambda *_given: str(tmp_path / "models" / "big"))
    monkeypatch.setattr(server_manager, "ask_after_start", lambda *_given, **_options: None)
    monkeypatch.setattr(instance_health, "probe_http_health", lambda _row: Path("job").exists())
    monkeypatch.setattr(instance_health, "why_no_answer", lambda _row: "" if big.answers else "No answer.")
    monkeypatch.setattr(instance_warmup, "why_no_answer", lambda _row: "")
    big.log = Path(settings.LOGS_DIR) / f"big_{row.port}.log"
    yield big
    row.refresh_from_db()
    if row.pid:
        server_manager.stop_instance(row)


def start(big):
    try:
        server_manager.restart_instance(big.row)
    finally:
        big.row.refresh_from_db()


@pytest.mark.ac("MLX-294:AC1")
def test_the_main_mac_starts_every_part(big):
    start(big)
    assert big.row.status == "RUNNING" and big.ended == []
    assert [(name, asked.rank, asked.parts, asked.files) for name, asked in big.asked] == [
        ("Laptop", 1, [4, 2, 1], "files of 2"), ("Mini", 2, [4, 2, 1], "files of 1")]
    assert big.asked[0][1].config == parts.settings_for_all(big.row.server_config)
    job = part.Job.model_validate_json(Path("job").read_text())
    assert (job.rank, job.macs, job.main, job.log) == (0, 3, None, str(big.log))
    assert [(helper.host, helper.port, helper.certificate) for helper in job.helpers] == [
        ("laptop", 41, "Laptop"), ("mini", 42, "Mini")]
    assert server_manager.is_instance_process(big.row.pid, big.row.port)


@pytest.mark.ac("MLX-294:AC1")
def test_a_model_that_does_not_answer_yet_is_not_ready(big):
    big.answers = False
    with pytest.raises(RuntimeError, match="No answer"):
        start(big)
    assert big.row.status == "FAILED" and sorted(big.ended) == ["Laptop", "Mini"]


@pytest.mark.ac("MLX-294:AC2")
def test_a_mac_that_refuses_its_part_is_named_and_the_others_stop(big):
    big.says["Mini"] = orders.Refused("Mini: Its part needs 9 GB, and this Mac has 3 GB for it.")
    with pytest.raises(RuntimeError, match="Mini: Its part needs 9 GB"):
        start(big)
    assert big.row.status == "FAILED" and "Laptop" in big.ended and not Path("job").exists()
    assert "Mini: Its part needs 9 GB" in explain(big.log).line


@pytest.mark.ac("MLX-294:AC2")
@pytest.mark.parametrize(("why", "said"), [
    ("Not enough memory.", "Laptop: Not enough memory."), (LinkError("Laptop does not answer."), "Laptop does not answer."),
])
def test_a_mac_that_stops_while_the_model_loads_is_named(big, monkeypatch, why, said):
    monkeypatch.setattr(sys.modules[__name__], "PROGRAM", "import sys; sys.stdin.read()")
    big.why["Laptop"] = why
    with pytest.raises(RuntimeError, match=said):
        start(big)
    assert said in explain(big.log).line


@pytest.mark.ac("MLX-294:AC2")
def test_when_this_mac_fails_its_own_reason_is_kept(big, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "PROGRAM", "raise SystemExit('Insufficient Memory')")
    with pytest.raises(RuntimeError, match="nsufficient Memory|Not enough memory"):
        start(big)
    assert explain(big.log).kind == "memory" and sorted(big.ended) == ["Laptop", "Mini"]


@pytest.mark.ac("MLX-294:AC2")
@pytest.mark.parametrize(("change", "said"), [
    (lambda big: big.macs[0].delete(), "no longer linked"),
    (lambda big: vars(big.row).update(launch_mode="MULTIMODAL", server_config={}) or big.row.save(), "Text mode"),
])
def test_what_cannot_be_shared_is_said(big, change, said):
    change(big)
    with pytest.raises((ValueError, RuntimeError), match=said):
        start(big)
    assert big.asked == [] and big.row.status == "FAILED"


@pytest.mark.ac("MLX-294:AC2")
def test_a_start_that_is_cancelled_ends_every_part(big, monkeypatch):
    monkeypatch.setattr(server_manager, "_stop_requested", lambda _number: True)
    with pytest.raises(server_manager.InstanceStartCancelled):
        start(big)
    assert big.row.status == "STOPPED" and sorted(big.ended) == ["Laptop", "Mini"]


@pytest.mark.ac("MLX-294:AC2")
@pytest.mark.parametrize(("log", "code", "said"), [
    ("Insufficient Memory", 1, "Not enough memory."), ("ValueError: bad", 1, "ValueError: bad"),
    ("", 1, "Its engine stopped."), ("ValueError: the main Mac stopped", 0, ""),
])
def test_a_helper_says_why_its_engine_stopped(tmp_path, log, code, said):
    """Not when its part only followed the others."""
    (tmp_path / "log").write_text(log)
    program = subprocess.Popen([sys.executable, "-c", f"raise SystemExit({code})"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    program.wait()
    parts._running[7] = parts._Running(program, tmp_path / "log", 10)
    assert parts.stop(7) == {"problem": said} and parts.stop(7) == {"problem": ""}


@pytest.mark.ac("MLX-294:AC2")
@pytest.mark.parametrize(("ending", "is_alone", "noted"), [
    ("os.kill(os.getpid(), 9)", True, "signal 9"), ("sys.exit(1)", True, ""),
    ("os.kill(os.getppid(), 15); time.sleep(60)", False, ""),
])
def test_the_program_knows_whether_its_own_engine_ended_everything(tmp_path, ending, is_alone, noted):
    """The last one: the model is stopped by the user."""
    before = signal.getsignal(signal.SIGTERM)
    job = part.Job(command=[sys.executable, "-c", f"import os, sys, time; {ending}"], log=str(tmp_path / "log"), rank=0, macs=1)
    assert asyncio.run(part.run(job, None, None)) is is_alone
    text = (tmp_path / "log").read_text()
    assert noted in text and bool(text) is bool(noted)
    signal.signal(signal.SIGTERM, before)


@pytest.mark.ac("MLX-294:AC2")
def test_a_part_that_is_already_over_is_noticed_at_once():
    """Its Mac gave its port, then nobody listens there: to wait would hide it for a minute."""
    ended = []

    async def reach():
        road = tunnel.to_helper("127.0.0.1", free_port(), ssl.create_default_context(), tunnel.LEAVES)
        await asyncio.wait_for(tunnel.carry(road, road, lambda: ended.append(1)), 5)

    asyncio.run(reach())
    assert ended == [1]


@pytest.mark.ac("MLX-294:AC3")
@pytest.mark.parametrize(("error", "said"), [
    (httpx.RemoteProtocolError, "The answer stopped before its end"), (httpx.ConnectError, "Could not reach"),
])
def test_a_whole_answer_that_is_cut_ends_with_a_clear_error(app, upstream, error, said):  # noqa: F811
    """The one that is sent word by word: test_gateway_nothing_lost.py and the trial of the ticket."""
    def stop(_request):
        raise error("gone")

    upstream._reply = stop
    model("big")
    question = {"model": "big", "messages": CHAT}
    answer = app.post("/v1/chat/completions", json=question, headers={"Authorization": f"Bearer {ADMIN}"})
    assert answer.status_code == 502 and said in answer.json()["error"]["message"]


@pytest.mark.ac("MLX-294:AC4")
def test_a_shared_model_waits_for_its_macs_then_starts_again(big, monkeypatch):
    tries = []
    monkeypatch.setattr(instance_watchdog, "restart_instance", lambda row, **_options: tries.append(row.pk))
    ops = {"restart_attempts": 3, "restart_frozen_until": "2999-01-01T00:00:00Z"}
    InferenceInstance.objects.update(status="FAILED", server_config={"ops": ops})
    MacLink.objects.filter(name="Mini").update(is_here=False)
    big.log.parent.mkdir()

    def look():
        instance_watchdog._attempt_auto_restart(InferenceInstance.objects.get(pk=big.row.pk))

    look()
    look()
    assert tries == [] and big.log.read_text().count("It waits for Mini, then starts again.") == 1
    MacLink.objects.update(is_here=True)
    look()
    assert tries == [big.row.pk]
    assert "waits_for" not in InferenceInstance.objects.get(pk=big.row.pk).server_config["ops"]


@pytest.mark.ac("MLX-294:AC4")
@pytest.mark.parametrize(("worked", "starts"), [(timedelta(minutes=2), True), (timedelta(seconds=5), False)])
def test_a_cable_that_moves_again_and_again_does_not_block_a_shared_model(big, monkeypatch, worked, starts):
    """The Wi-Fi takes over at once: the Mac is never seen away. Only a model that stops at once uses up its tries."""
    tries = []
    monkeypatch.setattr(instance_watchdog, "restart_instance", lambda row, **_options: tries.append(row.pk))
    now = timezone.now()
    ops = {"restart_attempts": 3, "last_restart_at": (now - worked).isoformat()}
    InferenceInstance.objects.update(status="FAILED", stopped_at=now, server_config={"ops": ops})
    instance_watchdog._attempt_auto_restart(InferenceInstance.objects.get(pk=big.row.pk))
    assert bool(tries) is starts


@pytest.mark.ac("MLX-294:AC4")
def test_a_shared_model_that_waits_keeps_the_choices_of_the_user(big, monkeypatch):
    monkeypatch.setattr(instance_watchdog, "restart_instance", lambda *_given, **_options: pytest.fail("started"))
    MacLink.objects.filter(name="Mini").delete()
    assert [wait.mac for wait in shared.waits(big.row)] == ["a Mac that is no longer linked"]
    big.row.status, big.row.server_config = "FAILED", {"ops": {"lifecycle_mode": "manual"}}
    big.row.save()
    instance_watchdog._attempt_auto_restart(big.row)
    assert not big.log.exists()


@pytest.mark.ac("MLX-294:AC5")
def test_the_stop_of_the_model_ends_its_program(big):
    """Its roads end with it, and each other Mac then frees its memory (MLX-293)."""
    start(big)
    pid = big.row.pid
    server_manager.stop_instance(big.row, desired_state="stopped")
    assert big.row.status == "STOPPED" and not server_manager.is_instance_process(pid, big.row.port)


@pytest.mark.ac("MLX-294:AC5")
def test_only_the_part_of_each_mac_counts_in_its_memory(big, monkeypatch):
    monkeypatch.setattr(gpu_memory, "_need", lambda *_given: 70)
    monkeypatch.setattr(gpu_memory, "gpu_limit_bytes", lambda: 100)
    big.row.status = "RUNNING"
    big.row.save()
    gpu_memory.tell_held([{"size": 15}])
    assert memory_pressure.part_here(big.row) == 4 / 7
    assert (gpu_memory.running_bytes([big.row]), gpu_memory.gpu_room_bytes()) == (55, 45)
    big.row.shared = {}
    gpu_memory.tell_held([])
    assert gpu_memory.running_bytes([big.row]) == 70


def test_the_page_warns_for_the_part_of_this_mac_only(big, monkeypatch):
    monkeypatch.setattr(gpu_memory, "_need", lambda *_given: 140)
    monkeypatch.setattr(model_rows, "gpu_limit_bytes", lambda: 100)
    rows = [{"model": {}, "is_on": False, "instance": big.row, "name": "big", "mode": "TEXT"} | {"model": {"name": "big"}}]
    model_rows._add_memory_warnings(rows, [])
    assert rows[0]["memory_warning"] == ""


def test_no_other_mac_answers_alone_for_a_shared_model(big):
    """It has only a part: it would load the whole model."""
    assert big.row.engines_of_helpers() == [] and engines_of(big.row.pk) == []


def test_a_request_never_wakes_the_whole_model_on_a_helper(big):
    from orchestrator.gateway.router import GatewayRouteError

    with pytest.raises(GatewayRouteError) as refused:
        ensure_instance_ready("big")
    assert "not ready" in refused.value.message
