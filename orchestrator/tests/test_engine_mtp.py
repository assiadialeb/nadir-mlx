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
