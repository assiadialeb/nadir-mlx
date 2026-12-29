"""The number of tokens that fast generation guesses follows the text (MLX-282)."""

from __future__ import annotations

import inspect
import logging
import random
import sys
from types import ModuleType, SimpleNamespace

import pytest

from orchestrator import engine_guesses, engine_mtp

pytestmark = pytest.mark.ticket("MLX-282")


def _draft(module="mtp_base"):
    """An accelerator whose way to guess comes from this file of mlx-vlm."""
    def draft_block(self):
        return None

    draft_block.__module__ = f"mlx_vlm.speculative.drafters.{module}"
    return type("Draft", (), {"draft_block": draft_block})()


class Batch:
    """``MTPBatch``: each guess is accepted with the same chance, and costs some time.

    As with the real one, the first two steps with another size are slower.
    """

    clock = 0.0

    def __init__(self, chance, *, asked=None, module="mtp_base", requests=1, size=4, guess=0.002):
        self.block_size = asked or size
        self.configured_block_size, self.requested_block_size = 2, asked
        self.draft, self.rows = _draft(module), [SimpleNamespace(draft=None) for _ in range(requests)]
        self.chance, self.guess, self.sizes, self.luck = chance, guess, [], random.Random(7)

    def step(self, budgets, positions, thinking_budget_criteria=None):
        size = min(self.block_size, min(budgets) + 1)
        is_new = self.sizes[-2:] != [size, size]
        Batch.clock += (0.022 + self.guess * size) * (1.4 if is_new else 1)
        self.sizes.append(size)
        kept = 0
        while kept < size - 1 and self.luck.random() < self.chance:
            kept += 1
        return [[0] * (kept + 1) for _ in self.rows]


@pytest.fixture()
def installed(monkeypatch):
    """The engine with the choice of the size, and a clock that only the steps move."""
    module = ModuleType("mlx_vlm.speculative.mtp")
    module.MTPBatch = type("MTPBatch", (Batch,), {"step": Batch.step})
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(engine_guesses.time, "perf_counter", lambda: Batch.clock)
    engine_guesses.install_in_mlx_vlm()
    return module.MTPBatch


def _sizes(batch, steps=300, budget=1000):
    for _ in range(steps):
        batch.step([budget] * len(batch.rows), [0] * len(batch.rows))
    return batch.sizes


def _usual(sizes):
    late = sizes[-100:]
    return max(set(late), key=late.count)


@pytest.mark.ac("AC1")
def test_ac1_the_block_grows_when_the_guesses_are_accepted_and_shrinks_when_they_are_not(installed):
    assert _usual(_sizes(installed(0.97))) >= 7
    assert _usual(_sizes(installed(0.3))) <= 3


@pytest.mark.ac("AC1")
def test_ac1_it_follows_a_text_that_changes(installed):
    batch = installed(0.97)
    _sizes(batch)
    batch.chance = 0.3

    assert _usual(_sizes(batch)) <= 3


@pytest.mark.ac("AC1")
def test_ac1_a_model_where_a_guess_costs_a_lot_guesses_less(installed):
    assert _usual(_sizes(installed(0.8, guess=0.03))) < _usual(_sizes(installed(0.8, guess=0.0005, module="qwen3_5_mtp")))


@pytest.mark.ac("AC1")
@pytest.mark.parametrize("module", sorted(engine_guesses._REPEAT))
def test_ac1_each_family_that_repeats_its_layer_has_it(installed, module):
    sizes = _sizes(installed(0.97, module=module, size=2))

    assert sizes[0] == 2 and max(sizes) > 4 and max(sizes) <= engine_guesses._LARGEST


@pytest.mark.ac("AC1")
def test_ac1_several_requests_keep_the_choice_of_mlx_vlm(installed):
    batch = installed(0.97, requests=2)
    assert set(_sizes(batch, 40)) == {4}

    batch.rows.pop()

    assert _usual(_sizes(batch)) >= 7


def test_what_a_step_takes_is_kept_for_the_next_answer(installed):
    first = installed(0.9)
    _sizes(first)
    second = installed(0.9)
    second.draft = first.draft
    second.step([1000], [0])

    assert second.guesses._costs is first.guesses._costs and second.guesses is not first.guesses


@pytest.mark.ac("AC2")
def test_ac2_the_size_of_the_user_stays(installed):
    assert set(_sizes(installed(0.97, asked=3))) == {3}


@pytest.mark.ac("AC2")
def test_ac2_an_accelerator_with_its_own_depth_keeps_it(installed):
    assert set(_sizes(installed(0.97, module="granite_docling_mtp"))) == {4}


@pytest.mark.ac("AC3")
def test_ac3_it_leaves_the_accelerator_at_rest(installed):
    engine_mtp.install_in_mlx_vlm(2)
    crowded = installed(0.97, requests=2)

    assert set(_sizes(crowded, 40)) == {1} and not hasattr(crowded, "guesses")


def test_the_end_of_an_answer_teaches_nothing(installed):
    batch = installed(0.97)
    _sizes(batch, steps=5, budget=2)

    assert batch.guesses._steps == 0


def test_a_step_that_fails_leaves_the_batch_as_it_was(installed):
    batch = installed(0.9)
    with pytest.raises(TypeError):
        batch.step(None, [])

    assert (batch.block_size, batch.configured_block_size, batch.requested_block_size) == (4, 2, None)


@pytest.mark.ac("AC5")
@pytest.mark.parametrize("change", ["gone", "other options"])
def test_ac5_another_engine_keeps_its_own_choice_and_the_log_says_so(monkeypatch, caplog, change):
    module = ModuleType("mlx_vlm.speculative.mtp")
    module.MTPBatch = type("MTPBatch", (), {"step": lambda self, rows: rows})
    before = module.MTPBatch.step
    monkeypatch.setitem(sys.modules, module.__name__, None if change == "gone" else module)

    with caplog.at_level(logging.WARNING, logger=engine_guesses.__name__):
        engine_guesses.install_in_mlx_vlm()

    assert "same number of tokens" in caplog.text and module.MTPBatch.step is before


@pytest.mark.ac("AC5")
def test_ac5_the_installed_engine_has_what_is_changed():
    mtp = pytest.importorskip("mlx_vlm.speculative.mtp")
    source = inspect.getsource(mtp.MTPBatch)

    assert list(inspect.signature(mtp.MTPBatch.step).parameters) == engine_mtp._STEP
    assert all(name in source for name in ("self.block_size", "self.configured_block_size", "self.requested_block_size"))
