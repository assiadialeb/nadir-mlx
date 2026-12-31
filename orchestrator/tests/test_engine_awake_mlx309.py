"""MLX-309: the GPU stays ready for a few minutes after a request."""

import logging
import types

import pytest

from orchestrator import engine_awake

pytestmark = pytest.mark.ticket("MLX-309")


@pytest.fixture
def engine(monkeypatch):
    """The loop of mlx-vlm, with a clock of our own: `touches` notes when the GPU gets a tiny job."""
    state = types.SimpleNamespace(now=1000.0, touches=[], waiting=[])

    class ResponseGenerator:
        def _collect_pending_requests(self, *, active, capacity=None):
            found, state.waiting = state.waiting, []
            return found, False

    state.generator = ResponseGenerator
    modules = {"mlx_vlm.server.generation": types.SimpleNamespace(ResponseGenerator=ResponseGenerator)}
    monkeypatch.setattr(engine_awake.importlib, "import_module", modules.__getitem__)
    monkeypatch.setattr(engine_awake.time, "monotonic", lambda: state.now)
    monkeypatch.setattr(engine_awake, "touch", lambda: state.touches.append(state.now))

    def run(seconds, active=False):
        for _ in range(int(seconds * 10)):
            state.now += 0.1
            state.worker._collect_pending_requests(active=active, capacity=4)

    state.run = run
    return state


@pytest.fixture
def ready(engine):
    engine_awake.install_in_mlx_vlm()
    engine.worker = engine.generator()
    return engine


@pytest.mark.ac("MLX-309:AC1")
def test_ac1_the_gpu_is_kept_ready_after_a_request(ready):
    ready.waiting = ["question"]
    assert ready.worker._collect_pending_requests(active=False) == (["question"], False)

    ready.run(10)

    assert 15 <= len(ready.touches) <= 20


@pytest.mark.ac("MLX-309:AC2")
def test_ac2_it_rests_five_minutes_after_the_last_request(ready):
    ready.run(1, active=True)
    ready.run(300)
    seen = len(ready.touches)
    ready.run(60)

    assert seen > 0 and len(ready.touches) == seen


@pytest.mark.ac("MLX-309:AC2")
def test_ac2_a_model_never_used_does_nothing(ready):
    ready.run(60)

    assert ready.touches == []


@pytest.mark.ac("MLX-309:AC3")
def test_ac3_nothing_is_added_while_an_answer_is_written(ready):
    ready.run(60, active=True)

    assert ready.touches == []


@pytest.mark.ac("MLX-309:AC4")
@pytest.mark.parametrize("changed", ["signature", "gone"])
def test_ac4_another_mlx_vlm_is_left_as_it_is(engine, changed, caplog):
    if changed == "signature":
        engine.generator._collect_pending_requests = lambda self: ([], False)
    else:
        del engine.generator._collect_pending_requests
    before = vars(engine.generator).copy()

    with caplog.at_level(logging.WARNING):
        engine_awake.install_in_mlx_vlm()

    assert vars(engine.generator) == before and "slow after a pause" in caplog.text


@pytest.mark.ac("MLX-309:AC1")
@pytest.mark.ac("MLX-309:AC3")
def test_ac1_ac3_the_text_server_is_kept_ready_too(engine):
    class ResponseGenerator:
        def _next_request(self, timeout=None):
            return engine.waiting.pop() if engine.waiting else None

    engine_awake.install_in_mlx_lm(types.SimpleNamespace(ResponseGenerator=ResponseGenerator))
    worker = ResponseGenerator()

    def ask(timeout):
        engine.now += 1
        return worker._next_request(timeout)

    assert [ask(0.1), engine.touches] == [None, []]  # Never used yet.
    engine.waiting = ["question"]
    assert ask(0.1) == "question"
    ask(None)  # Writes.
    assert engine.touches == []
    ask(0.1)
    assert engine.touches == [engine.now]


@pytest.mark.ac("MLX-309:AC1")
def test_ac1_the_tiny_job_reaches_the_gpu(monkeypatch):
    done = []
    fake = types.SimpleNamespace(zeros=lambda shape: 0, eval=done.append)
    monkeypatch.setattr(engine_awake.importlib, "import_module", {"mlx.core": fake}.__getitem__)

    engine_awake.touch()

    assert done == [1]
