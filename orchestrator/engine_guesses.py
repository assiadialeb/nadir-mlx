"""Choose how many tokens fast generation (MTP) guesses, from the ones that are accepted (MLX-282, MLX-290).

mlx-vlm keeps the same number for a whole answer. But code is easier to guess than a story, and a guess
costs more on some models than on others. Here the number follows both, for each family whose accelerator
guesses one token after the other. The answer does not change: the model still checks each token.

With several requests at once a guess costs more and helps less. When the model goes faster alone, there is no
guess at all: the accelerator rests, and looks from time to time whether it can help again.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from statistics import median
from typing import Any

from orchestrator import engine_mtp

logger = logging.getLogger(__name__)

# The accelerators that can guess any number of tokens: they repeat the same layer. The others stop at their own depth.
_REPEAT = frozenset({"mtp_base", "qwen3_5_mtp", "glm_moe_dsa_mtp", "glm5_next_mtp", "ernie5_5_mtp", "gemma4_assistant"})
# A block is the last sure token, then the guesses. With the token only, the accelerator rests.
_REST, _LARGEST = 1, 8
# The weight of the last step in what is known of the text: more at the start of an answer, when little is known.
_LAST = 0.05
_LITTLE = 5
# Neutral at the start of an answer: it neither grows nor shrinks the usual block.
_FIRST_CHANCE = 0.6
# A place that was never reached is a little worse than the one before it.
_FURTHER = 0.9
# The first steps with a new size, or after a long prompt, are slower than the next ones: their time says nothing.
_WARM_UP = 2
# Another size must promise this much more, or the choice moves at each step for nothing.
_WORTH_IT = 1.06
# After so many steps, try a neighbour for a few: what is known of it may be old, or only supposed.
_LOOK_AROUND = 64
_TRY = 4
# Not for a neighbour that is clearly slower.
_CLOSE = 0.98
# Before two sizes are measured: what one more guess adds to a step.
_COST_OF_A_GUESS = 0.05


class Costs:
    """How long a step takes for each size. Kept from one answer to the next."""

    def __init__(self) -> None:
        self._times: dict[int, deque[float]] = {}

    def add(self, size: int, seconds: float) -> None:
        self._times.setdefault(size, deque(maxlen=7)).append(seconds)

    def knows(self, size: int) -> bool:
        return size in self._times

    def of(self, size: int) -> float:
        """The usual time, or what the nearest size lets expect."""
        # At rest the model works in another way: it says nothing of what a guess costs.
        known = {length: median(times) for length, times in self._times.items() if (length == _REST) == (size == _REST)}
        if not known:
            alone = median(self._times[_REST]) if self.knows(_REST) else 1.0
            return alone * (1 + _COST_OF_A_GUESS * size)
        if size in known:
            return known[size]
        near = min(known, key=lambda length: abs(length - size))
        short, long = min(known), max(known)
        one_more = (known[long] - known[short]) / (long - short) if long > short else 0.0
        if one_more <= 0:
            one_more = _COST_OF_A_GUESS * known[near]
        return max(known[near] + one_more * (size - near), known[near] / 2)


class Guesses:
    """The size of the next block of a request, or of several that run together."""

    def __init__(self, size: int, costs: Costs) -> None:
        self.size, self._usual, self._costs = size, size, costs
        # The chance that the guess at this place is accepted, when the ones before it are.
        self._chances: list[float] = []
        self._steps = self._same = self._tries = 0
        self._last = 0
        if not costs.knows(_REST):
            self.size, self._tries = _REST, _TRY

    def learn(self, size: int, kept: list[int], seconds: float) -> None:
        """`kept`: how many guesses of each request were accepted."""
        self._steps += 1
        self._same = self._same + 1 if self._last == size else 1
        self._last = size
        # The first refused guess counts; the ones after it were not checked.
        weight = max(_LAST, 1 / (_LITTLE + self._steps))
        for place in range(min(max(kept) + 1, size - 1)):
            tried = [place < count for count in kept if place <= count]
            self._chances[place:place + 1] = [self._chance(place) * (1 - weight) + sum(tried) / len(tried) * weight]
        if self._same > _WARM_UP:
            self._costs.add(size, seconds)
        self._choose()

    def _chance(self, place: int) -> float:
        reached = len(self._chances)
        if place < reached:
            return self._chances[place]
        return self._chances[-1] * _FURTHER ** (place - reached + 1) if reached else _FIRST_CHANCE

    def _speed(self, size: int) -> float:
        tokens = reached = 1.0
        for place in range(size - 1):
            reached *= self._chance(place)
            tokens += reached
        return tokens / self._costs.of(size)

    def _choose(self) -> None:
        if self._tries:
            self._tries -= 1
            if self._tries:
                return
        best = max(range(_REST, _LARGEST + 1), key=self._speed)
        if self._speed(best) > self._speed(self._usual) * _WORTH_IT:
            self._usual = best
        self.size = self._usual
        if self._same >= _LOOK_AROUND:
            near = max((size for size in (self._usual - 1, self._usual + 1) if _REST <= size <= _LARGEST), key=self._speed)
            # At rest, nothing is learned of the text.
            if self._usual == _REST or self._speed(near) > self._speed(self._usual) * _CLOSE:
                self.size, self._tries = near, _TRY


def install_in_mlx_vlm() -> None:
    batch = engine_mtp.batch_of_mlx_vlm()
    if batch is None:
        logger.warning("Fast generation (MTP) guesses the same number of tokens for each text: this mlx-vlm works in another way.")
        return
    step = batch.step
    costs: dict[tuple[type, int], Costs] = {}
    engine_mtp.watch_the_group(batch)

    def _step(self: Any, budgets: Any, positions: Any, thinking_budget_criteria: Any = None) -> Any:
        if self.requested_block_size is not None or not engine_mtp.can_rest(self) or not _can_repeat(self.draft):
            return step(self, budgets, positions, thinking_budget_criteria)
        guesses = _guesses_of(self, costs)
        size = guesses.size
        if size > _REST and engine_mtp.is_resting(self):
            return engine_mtp.rest(self, budgets, positions, thinking_budget_criteria, is_last=True)
        start = time.perf_counter()
        if size == _REST:
            answers = engine_mtp.rest(self, budgets, positions, thinking_budget_criteria)
        else:
            answers = _step_of(self, size, step, budgets, positions, thinking_budget_criteria)
        # Near the end of an answer the block is cut: it says nothing of this size.
        if min(budgets) >= size:
            guesses.learn(size, [len(answer) - 1 for answer in answers], time.perf_counter() - start)
        return answers

    batch.step = _step


def _step_of(batch: Any, size: int, step: Any, *given: Any) -> Any:
    before = batch.block_size, batch.configured_block_size, batch.requested_block_size
    batch.block_size = batch.configured_block_size = batch.requested_block_size = size
    try:
        return step(batch, *given)
    finally:
        batch.block_size, batch.configured_block_size, batch.requested_block_size = before


def _guesses_of(batch: Any, costs: dict[tuple[type, int], Costs]) -> Guesses:
    """One choice for each number of requests that run together."""
    known, together = vars(batch).setdefault("guesses", {}), len(batch.rows)
    if together not in known:
        known[together] = Guesses(batch.block_size, costs.setdefault((type(batch.draft), together), Costs()))
    return known[together]


def _can_repeat(draft: Any) -> bool:
    return getattr(type(draft), "draft_block", _can_repeat).__module__.rpartition(".")[2] in _REPEAT
