"""The accelerator (MTP) rests by itself while many requests run (MLX-215)."""

from __future__ import annotations

import inspect
import logging
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import mlx.core
import numpy
import pytest

from orchestrator import engine_mtp
from orchestrator.server_manager import _build_launch_command

# Without MLX, as on Linux, conftest puts a mock in its place. For these arrays, numpy does the same work.
mx = numpy if isinstance(mlx.core, MagicMock) else mlx.core

pytestmark = pytest.mark.ticket("MLX-215")


class Draft:
    """The accelerator of one request: it must read each token once, in order."""

    depth = 1

    def __init__(self):
        self.read, self.places = [], []

    def draft_block(self, bonus, _hidden, _cache, size, _sampler, dtype):
        return mx.arange(bonus + 1, bonus + size, dtype=dtype)[None]

    def accept_verified_tokens(self, hidden, proposed, accepted, tokens, _sampler, _dtype):
        assert hidden.shape[1] >= accepted + 1
        self.read += [*proposed[0, :accepted].tolist(), tokens[-1]]

    def set_shared_kv(self, _shared, kv_offset):
        self.places.append(kv_offset)


class Batch:
    """What ``MTPBatch.step`` does with its rows. The next token is always the one before, plus one."""

    def __init__(self, count):
        self.block_size, self.tried = 3, []
        self.rows = [self.row() for _ in range(count)]

    @staticmethod
    def row():
        return SimpleNamespace(draft=Draft(), bonus=0, rng=SimpleNamespace(draft_call=lambda work, *given: work(*given)))

    def step(self, budgets, positions, thinking_budget_criteria=None):
        size, answers = self.block_size, []
        for row in self.rows:
            proposed = row.draft.draft_block(row.bonus, None, None, size, None, mx.int32)
            tokens = [row.bonus + number for number in range(1, size + 1)]
            row.draft.accept_verified_tokens(mx.zeros((1, size, 4)), proposed, size - 1, tokens, None, mx.int32)
            row.bonus = tokens[-1]
            row.draft.set_shared_kv({}, kv_offset=row.bonus)
            answers.append(tokens)
        self.tried.append(size - 1)
        return answers


@pytest.fixture()
def batch(monkeypatch):
    monkeypatch.setattr(mlx, "core", mx)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    kind = type("MTPBatch", (Batch,), {"step": Batch.step})
    module = ModuleType("mlx_vlm.speculative.mtp")
    module.MTPBatch = kind
    monkeypatch.setitem(sys.modules, "mlx_vlm.speculative.mtp", module)
    return kind


def go(batch, times):
    for _ in range(times):
        batch.step([99] * len(batch.rows), [0] * len(batch.rows))


@pytest.mark.ac("AC2")
def test_ac2_it_works_for_a_few_requests_and_rests_for_many(batch):
    engine_mtp.install_in_mlx_vlm(3)
    few, many = batch(2), batch(3)
    go(few, 2)
    go(many, 2)
    assert (few.tried, many.tried) == ([2, 2], [0, 0])
    assert few.block_size == many.block_size == 3


@pytest.mark.ac("AC3")
@pytest.mark.parametrize("rest", [1, 5, engine_mtp._MOST_MISSED + 3])
def test_ac3_a_request_continues_when_the_mode_changes(batch, rest):
    engine_mtp.install_in_mlx_vlm(2)
    pair = batch(1)
    first = pair.rows[0]
    go(pair, 2)
    places = list(first.draft.places)
    pair.rows.append(batch.row())
    go(pair, rest)
    assert first.draft.draft.places == places  # Its place is the one of the first token it did not read.
    assert first.draft.depth == 1
    pair.rows.pop()
    go(pair, 2)
    assert pair.tried == [2, 2, *[0] * rest, 2, 2]
    assert isinstance(first.draft, Draft)
    assert first.draft.read == list(range(1, first.bonus + 1))


def test_what_is_missed_does_not_fill_the_memory(batch):
    engine_mtp.install_in_mlx_vlm(1)
    alone = batch(1)
    go(alone, engine_mtp._MOST_MISSED + 1)
    resting = alone.rows[0].draft
    assert (len(resting.draft.read), len(resting._missed)) == (engine_mtp._MOST_MISSED, 1)


def test_a_step_that_fails_keeps_the_size_of_the_batch(batch):
    engine_mtp.install_in_mlx_vlm(1)
    broken = batch(1)
    broken.rows[0].bonus = None
    with pytest.raises(TypeError):
        go(broken, 1)
    assert broken.block_size == 3


@pytest.mark.ac("AC4")
@pytest.mark.parametrize("change", ["gone", "renamed", "other options"])
def test_ac4_another_engine_starts_without_it_and_the_log_says_so(batch, monkeypatch, caplog, change):
    if change == "gone":
        monkeypatch.setitem(sys.modules, "mlx_vlm.speculative.mtp", None)
    elif change == "renamed":
        del sys.modules["mlx_vlm.speculative.mtp"].MTPBatch
    else:
        batch.step = lambda self, rows: rows
    before = batch.step
    with caplog.at_level(logging.WARNING, logger=engine_mtp.__name__):
        engine_mtp.install_in_mlx_vlm(8)
    assert "stays on when many requests run together" in caplog.text
    assert batch.step is before


@pytest.mark.ac("AC4")
def test_ac4_the_installed_engine_has_what_is_changed():
    mtp = pytest.importorskip("mlx_vlm.speculative.mtp")
    base = pytest.importorskip("mlx_vlm.speculative.drafters.mtp_base")
    assert list(inspect.signature(mtp.MTPBatch.step).parameters) == engine_mtp._STEP
    source = inspect.getsource(mtp.MTPBatch)
    assert all(name in source for name in ("self.block_size", "row.draft.draft_block", "accept_verified_tokens", "row.draft.set_shared_kv"))
    assert "def accept_verified_tokens(" in inspect.getsource(base)


@pytest.mark.parametrize(("name", "advanced", "is_there"), [
    ("Qwen3.8-Flash-Next-4bit-mtp", {"draft_kind": "mtp"}, True),
    ("Qwen3.8-Flash-Next-4bit-mtp", {}, False),
    ("NemoChonk-Nano-95B-A7B-Preview", {"draft_kind": "mtp"}, False),  # Not measured.
])
def test_only_a_measured_family_with_its_accelerator_gets_it(settings, name, advanced, is_there):
    settings.MODELS_DIR = "/tmp"
    command = _build_launch_command(f"/tmp/{name}", 11440, "MULTIMODAL", {"advanced": advanced}, name)
    assert (f"--{engine_mtp.FLAG}" in command) == is_there


# --- A JSON format (MLX-257) ---


class Worker:
    """``ResponseGenerator`` of mlx-vlm: it refuses a format with an accelerator, then makes one group by key."""

    def __init__(self, draft="accelerator"):
        self.draft_model, self.groups = draft, {}

    def generate(self, prompt, images=None, args=None):
        if self.draft_model is not None and args is not None and args.logits_processors is not None:
            raise ValueError("Structured response_format is not supported with speculative decoding.")
        request = SimpleNamespace(prompt=prompt, args=args)
        key = self._batch_key(request)
        group = self.groups.setdefault(key, None) or self._new_batch(args)
        self.groups[key] = group
        group.requests.append((prompt, args and args.logits_processors))

    def _batch_key(self, request):
        return (getattr(request.args, "temperature", 1),)

    def _new_batch(self, _args):
        return SimpleNamespace(draft_model=self.draft_model, draft_kind="mtp", requests=[])


@pytest.fixture()
def worker_kind():
    kind = type("ResponseGenerator", (Worker,), dict(vars(Worker)))
    engine_mtp.answer_json_without_draft_in_mlx_vlm(SimpleNamespace(ResponseGenerator=kind))
    return kind


def _asks(processors=None):
    return SimpleNamespace(temperature=0, logits_processors=processors)


@pytest.mark.ticket("MLX-257")
@pytest.mark.ac("MLX-257:AC1")
@pytest.mark.ac("MLX-257:AC2")
def test_a_json_format_has_its_own_group_without_the_accelerator(worker_kind):
    worker, asked = worker_kind(), _asks(["json"])
    worker.generate("text", args=_asks())
    worker.generate("json", None, asked)
    worker.generate("more text", args=_asks())
    worker.generate("more json", args=_asks(["other json"]))
    worker.generate("nothing chosen")
    fast, plain, _default = worker.groups.values()
    assert (fast.draft_model, fast.draft_kind) == ("accelerator", "mtp")
    assert fast.requests == [("text", None), ("more text", None)]
    assert (plain.draft_model, plain.draft_kind) == (None, None)
    assert plain.requests == [("json", ["json"]), ("more json", ["other json"])]
    assert vars(asked) == vars(_asks(["json"]))  # The server reads it again to write the answer.


@pytest.mark.ticket("MLX-257")
@pytest.mark.ac("MLX-257:AC2")
def test_without_an_accelerator_nothing_changes(worker_kind):
    worker = worker_kind(draft=None)
    worker.generate("text", args=_asks())
    worker.generate("json", args=_asks(["json"]))
    assert [group.requests for group in worker.groups.values()] == [[("text", None), ("json", ["json"])]]


@pytest.mark.ticket("MLX-257")
@pytest.mark.ac("MLX-257:AC3")
def test_the_installed_engine_makes_its_groups_the_same_way():
    generation = pytest.importorskip("mlx_vlm.server.generation")
    worker = generation.ResponseGenerator
    assert "args" in inspect.signature(worker.generate).parameters
    assert list(inspect.signature(worker._batch_key).parameters) == ["self", "request"]
    assert list(inspect.signature(worker._new_batch).parameters) == ["self", "args"]
    # The accelerator of a group is read again for each prompt, and the key is made before the group.
    batch = inspect.getsource(sys.modules[generation.BatchGenerator.__module__].BatchGenerator)
    assert 'draft_model=getattr(self, "draft_model", None)' in batch
    run = inspect.getsource(worker._run_batches)
    assert run.index("self._batch_key(request)") < run.index("self._start_batch_request(request")
