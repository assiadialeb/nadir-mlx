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
        self.greedy, self.alone, self.is_resting = True, 0.024, False

    def step(self, budgets, positions, thinking_budget_criteria=None):
        size = min(self.block_size, min(budgets) + 1)
        is_new = self.sizes[-2:] != [size, size]
        Batch.clock += (0.022 + self.guess * size) * (1.4 if is_new else 1)
        self.sizes.append(size)
        kept = 0
        while kept < size - 1 and self.luck.random() < self.chance:
            kept += 1
        return [[0] * (kept + 1) for _ in self.rows]

    def rest(self, budgets, positions, criteria, *, is_last=False):
        """``engine_mtp.rest``: one token each, in the time ``alone``."""
        Batch.clock += self.alone
        self.sizes.append(1)
        self.is_resting = not is_last
        return [[0] for _ in self.rows]

    def snapshot(self, index):
        return self

    extend = filter = snapshot


@pytest.fixture()
def installed(monkeypatch):
    """The engine with the choice of the size, and a clock that only the steps move."""
    module = ModuleType("mlx_vlm.speculative.mtp")
    module.MTPBatch = type("MTPBatch", (Batch,), {"step": Batch.step})
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(engine_guesses.time, "perf_counter", lambda: Batch.clock)
    monkeypatch.setattr(engine_mtp, "rest", Batch.rest)
    monkeypatch.setattr(engine_mtp, "is_resting", lambda batch: batch.is_resting)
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

    assert set(sizes[:engine_guesses._TRY]) == {1}  # First, how fast the model is alone.
    assert max(sizes) > 4 and max(sizes) <= engine_guesses._LARGEST


@pytest.mark.ticket("MLX-290")
@pytest.mark.ac("MLX-290:AC2")
@pytest.mark.parametrize("requests", [1, 4])
def test_the_accelerator_rests_when_the_model_is_faster_alone(installed, requests):
    slow, useful = (installed(chance, requests=requests, guess=0.004) for chance in (0.1, 0.97))
    slow.draft = useful.draft = _draft()

    assert _usual(_sizes(slow)) == 1 and _usual(_sizes(useful)) > 4


@pytest.mark.ticket("MLX-290")
@pytest.mark.ac("MLX-290:AC2")
def test_an_accelerator_at_rest_looks_whether_it_can_help_again(installed):
    batch = installed(0.1, guess=0.01)
    before = _sizes(batch)[-100:]
    batch.chance = 0.97

    assert before.count(1) > 90 and max(before) == 2  # It costs little to look.
    assert _usual(_sizes(batch, 600)) >= 4


@pytest.mark.ticket("MLX-290")
@pytest.mark.ac("MLX-290:AC3")
def test_each_number_of_requests_has_its_own_choice(installed):
    batch = installed(0.9, requests=3)
    batch.alone = 0.001
    assert _usual(_sizes(batch)) == 1

    del batch.rows[1:]
    batch.alone = 0.024

    assert _usual(_sizes(batch)) > 4


@pytest.mark.ticket("MLX-290")
def test_the_guesses_are_tried_as_soon_as_the_speed_alone_is_known(installed):
    assert max(_sizes(installed(0.9), steps=engine_guesses._TRY + 2)) >= 4


@pytest.mark.ticket("MLX-290")
def test_all_the_requests_of_a_group_count():
    guesses = engine_guesses.Guesses(4, engine_guesses.Costs())
    guesses.learn(4, [3, 0], 0.03)
    first, second, third = guesses._chances

    assert engine_guesses._FIRST_CHANCE > first and first < second and first < third


def _guesses(times, chances, usual):
    """A choice that already knows how long a step takes for each size, and what is accepted."""
    costs = engine_guesses.Costs()
    for size, seconds in times.items():
        for _ in range(engine_guesses._ENOUGH):
            costs.add(size, seconds)
    guesses = engine_guesses.Guesses(usual, costs)
    guesses._chances = chances
    return guesses


@pytest.mark.ticket("MLX-281")
def test_a_time_measured_at_a_bad_time_is_measured_again():
    guesses = _guesses({1: 0.007, 2: 0.011, 3: 0.0125, 4: 0.030}, [0.95, 0.95, 0.95], usual=3)
    sizes = []
    for _ in range(4 * engine_guesses._LOOK_AROUND):
        sizes.append(guesses.size)
        guesses.learn(guesses.size, [guesses.size - 1], 0.007 if guesses.size == 1 else 0.008 + 0.0015 * guesses.size)

    assert sizes[0] == 3 and _usual(sizes) >= 4


@pytest.mark.ticket("MLX-281")
def test_the_first_steps_with_a_size_say_nothing_of_its_time():
    guesses = engine_guesses.Guesses(4, engine_guesses.Costs())
    for seconds in (0.09, 0.05, 0.01, 0.01, 0.01):
        guesses.learn(1, [0], seconds)

    assert guesses._costs.of(1) == 0.01


@pytest.mark.ticket("MLX-281")
def test_what_is_no_longer_guessed_follows_the_place_before():
    guesses = _guesses({1: 0.007}, [0.3, 0.3, 0.3], usual=2)
    for _ in range(200):
        guesses.learn(2, [1], 0.01)

    assert guesses._chances[0] > 0.95 and guesses._chances[2] > 0.7


@pytest.mark.ticket("MLX-281")
def test_the_largest_size_does_not_look_further():
    largest = engine_guesses._LARGEST
    guesses = _guesses(dict.fromkeys(range(1, largest + 1), 0.01), [0.99] * largest, usual=largest)
    sizes = set()
    for _ in range(5 * engine_guesses._LOOK_AROUND):
        sizes.add(guesses.size)
        guesses.learn(guesses.size, [guesses.size - 1], 0.01)

    assert sizes == {1, largest - 1, largest}


def test_what_a_step_takes_is_kept_for_the_next_answer(installed):
    first = installed(0.9)
    _sizes(first)
    second = installed(0.9)
    second.draft = first.draft
    second.step([1000], [0])

    assert second.guesses[1]._costs is first.guesses[1]._costs and second.guesses[1] is not first.guesses[1]


@pytest.mark.ac("AC2")
def test_ac2_the_size_of_the_user_stays(installed):
    assert set(_sizes(installed(0.97, asked=3))) == {3}


@pytest.mark.ac("AC2")
def test_ac2_an_accelerator_with_its_own_depth_keeps_it(installed):
    assert set(_sizes(installed(0.97, module="granite_docling_mtp"))) == {4}


@pytest.mark.ac("AC3")
def test_ac3_draws_that_follow_one_another_keep_the_choice_of_mlx_vlm(installed):
    batch = installed(0.97)
    batch.greedy = batch.positioned = False

    assert set(_sizes(batch, 40)) == {4} and not hasattr(batch, "guesses")


def test_the_end_of_an_answer_teaches_nothing(installed):
    batch = installed(0.97)
    _sizes(batch, steps=5)
    known = batch.guesses[1]._steps
    _sizes(batch, steps=5, budget=1)

    assert known and batch.guesses[1]._steps == known


def test_a_step_that_fails_leaves_the_batch_as_it_was(installed):
    batch = installed(0.9)
    _sizes(batch, steps=engine_guesses._TRY + 1)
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
