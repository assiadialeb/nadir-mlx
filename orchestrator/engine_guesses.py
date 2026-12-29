"""Choose how many tokens fast generation (MTP) guesses, from the ones that are accepted (MLX-282).

mlx-vlm keeps the same number for a whole answer. But code is easier to guess than a story, and a guess
costs more on some models than on others. Here the number follows both, for each family whose accelerator
guesses one token after the other. The answer does not change: the model still checks each token.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import time
from collections import deque
from statistics import median
from typing import Any

logger = logging.getLogger(__name__)

# The accelerators that can guess any number of tokens: they repeat the same layer. The others stop at their own depth.
_REPEAT = frozenset({"mtp_base", "qwen3_5_mtp", "glm_moe_dsa_mtp", "glm5_next_mtp", "ernie5_5_mtp"})
_STEP = ["self", "budgets", "positions", "thinking_budget_criteria"]
# A block is the last sure token, then the guesses.
_SMALLEST, _LARGEST = 2, 8
# The weight of the last step in what is known of the text.
_LAST = 0.1
_FIRST_CHANCE = 0.7
# After a long prompt, the first steps are slower than the others.
_WARM_UP = 2
# Another size must promise this much more, or the choice moves at each step for nothing.
_WORTH_IT = 1.03
_LOOK_AROUND = 24
# Before two sizes are measured: what one more guess adds to a step.
_COST_OF_A_GUESS = 0.08


class Costs:
    """How long a step takes, for each number of requests and each size. Kept from one answer to the next."""

    def __init__(self) -> None:
        self._times: dict[tuple[int, int], deque[float]] = {}

    def add(self, rows: int, size: int, seconds: float) -> None:
        self._times.setdefault((rows, size), deque(maxlen=7)).append(seconds)

    def is_known(self, rows: int, size: int) -> bool:
        return (rows, size) in self._times

    def of(self, rows: int, size: int) -> float:
        """The usual time, or what the nearest size lets expect."""
        known = {length: median(times) for (count, length), times in self._times.items() if count == rows}
        if not known:
            return 1 + _COST_OF_A_GUESS * size
        if size in known:
            return known[size]
        near = min(known, key=lambda length: abs(length - size))
        short, long = min(known), max(known)
        one_more = (known[long] - known[short]) / (long - short) if long > short else 0.0
        if one_more <= 0:
            one_more = _COST_OF_A_GUESS * known[near]
        return max(known[near] + one_more * (size - near), known[near] / 2)


class Guesses:
    """The size of the next block of one group of requests."""

    def __init__(self, size: int, costs: Costs) -> None:
        self.size, self._usual, self._costs = size, size, costs
        # The chance that the guess at this place is accepted, when the ones before it are.
        self._chances: list[float] = []
        self._steps = 0

    def learn(self, rows: int, size: int, kept: float, seconds: float) -> None:
        """`kept`: how many guesses were accepted, on average for each request."""
        self._steps += 1
        for place in range(size - 1):
            if kept <= place - 1:
                break
            self._chances[place:place + 1] = [self._chance(place) * (1 - _LAST) + min(max(kept - place, 0.0), 1.0) * _LAST]
        if self._steps > _WARM_UP:
            self._costs.add(rows, size, seconds)
        self._choose(rows)

    def _chance(self, place: int) -> float:
        """A place that was never reached is as good as the last one that was."""
        if not self._chances:
            return _FIRST_CHANCE
        return self._chances[min(place, len(self._chances) - 1)]

    def _speed(self, rows: int, size: int) -> float:
        tokens = reached = 1.0
        for place in range(size - 1):
            reached *= self._chance(place)
            tokens += reached
        return tokens / self._costs.of(rows, size)

    def _choose(self, rows: int) -> None:
        near = [size for size in (self._usual - 1, self._usual + 1) if _SMALLEST <= size <= _LARGEST]
        best = max(near, key=lambda size: self._speed(rows, size))
        if self._speed(rows, best) > self._speed(rows, self._usual) * _WORTH_IT:
            self._usual = best
        self.size = self._usual
        if self._steps % _LOOK_AROUND == 0:
            # Try a neighbour for one step: what is known of it may be old, or only supposed.
            unknown = [size for size in near if not self._costs.is_known(rows, size)]
            self.size = unknown[0] if unknown else near[self._steps // _LOOK_AROUND % len(near)]


def install_in_mlx_vlm() -> None:
    try:
        batch = importlib.import_module("mlx_vlm.speculative.mtp").MTPBatch
        step = batch.step
        if list(inspect.signature(step).parameters) != _STEP:
            raise AttributeError("step")
    except (ImportError, AttributeError):
        logger.warning("Fast generation (MTP) guesses the same number of tokens for each text: this mlx-vlm works in another way.")
        return
    costs: dict[type, Costs] = {}

    def _step(self: Any, budgets: Any, positions: Any, thinking_budget_criteria: Any = None) -> Any:
        if self.requested_block_size is not None or self.block_size < _SMALLEST or not _can_repeat(self.draft):
            return step(self, budgets, positions, thinking_budget_criteria)
        guesses = getattr(self, "guesses", None)
        if guesses is None:
            guesses = self.guesses = Guesses(self.block_size, costs.setdefault(type(self.draft), Costs()))
        before = self.block_size, self.configured_block_size, self.requested_block_size
        size = guesses.size
        self.block_size = self.configured_block_size = self.requested_block_size = size
        start = time.perf_counter()
        try:
            answers = step(self, budgets, positions, thinking_budget_criteria)
        finally:
            self.block_size, self.configured_block_size, self.requested_block_size = before
        # Near the end of an answer the block is cut: it says nothing of this size.
        if min(budgets) >= size:
            kept = sum(len(tokens) for tokens in answers) / len(answers) - 1
            guesses.learn(len(answers), size, kept, time.perf_counter() - start)
        return answers

    batch.step = _step


def _can_repeat(draft: Any) -> bool:
    return getattr(type(draft), "draft_block", _can_repeat).__module__.rpartition(".")[2] in _REPEAT
