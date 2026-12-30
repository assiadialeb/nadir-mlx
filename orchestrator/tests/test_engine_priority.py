"""MLX-276: a chat server answers before the background work of the Mac."""

import subprocess
import sys
import threading
from importlib import import_module

import pytest

from orchestrator import engine_priority

pytestmark = pytest.mark.ticket("MLX-276")

_PROGRAM = """
import ctypes, threading
from orchestrator.engine_priority import answer_before_background_work
system = ctypes.CDLL(None)
answer_before_background_work()
seen = []
thread = threading.Thread(target=lambda: seen.append(system.qos_class_self()))
thread.start(); thread.join()
print(system.getpriority(6, 0), system.qos_class_self(), seen[0])
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="priorities of macOS")
def test_ac1_the_process_and_its_threads_get_the_priority_of_an_app():
    result = subprocess.run([sys.executable, "-c", _PROGRAM], capture_output=True, text=True, check=True)

    assert result.stdout.split() == ["2", "33", "33"]


class _System:
    """What the module asks of macOS, with the answer chosen by the test."""

    def __init__(self, answer):
        self.answer = answer
        self.classes = []

    def setpriority(self, *role):
        assert role == (6, 0, 2)
        return self.answer

    def pthread_set_qos_class_self_np(self, qos, _relative):
        self.classes.append(qos.value)


@pytest.fixture
def on_a_mac(monkeypatch):
    monkeypatch.setattr(threading.Thread, "run", threading.Thread.run)
    monkeypatch.setattr(engine_priority.sys, "platform", "darwin")

    def with_answer(answer):
        system = _System(answer)
        monkeypatch.setattr(engine_priority.ctypes, "CDLL", lambda _name: system)
        return system

    return with_answer


def test_ac1_each_new_thread_is_raised_and_still_does_its_work(on_a_mac):
    system, done = on_a_mac(0), []

    engine_priority.answer_before_background_work()
    thread = threading.Thread(target=done.append, args=("work",))
    thread.start()
    thread.join()

    assert system.classes == [0x21, 0x21] and done == ["work"]


@pytest.mark.parametrize("name", ["mlx_launcher", "mlx_vlm_launcher"])
def test_ac2_the_chat_servers_ask_for_it_before_they_load(name, monkeypatch):
    launcher = import_module(f"orchestrator.{name}")

    class Asked(Exception):
        pass

    def ask():
        raise Asked

    monkeypatch.setattr(launcher, "refuse_model_code", lambda _argv: None)
    monkeypatch.setattr(launcher, "answer_before_background_work", ask)
    monkeypatch.setattr(sys, "argv", [name, "--model", "/nowhere"])

    with pytest.raises(Asked):
        launcher.main()


def test_ac3_nothing_changes_when_macos_refuses(on_a_mac):
    system, run = on_a_mac(-1), threading.Thread.run

    engine_priority.answer_before_background_work()

    assert system.classes == [] and threading.Thread.run is run


def test_ac3_nothing_changes_on_another_system(on_a_mac, monkeypatch):
    system, run = on_a_mac(0), threading.Thread.run
    monkeypatch.setattr(engine_priority.sys, "platform", "linux")

    engine_priority.answer_before_background_work()

    assert system.classes == [] and threading.Thread.run is run
