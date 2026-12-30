"""Copy a passage that is written again, instead of guessing it word by word (MLX-306).

An answer often repeats its question: a file with one line changed, a quote, a table. When the last words were already in the text, the
ones that followed them are proposed at once, in the place of the guesses of the accelerator (MTP). The model checks them in the same way.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Iterable
from typing import Any

import mlx.core as mx
import numpy as np

from orchestrator import engine_guesses, engine_mtp

logger = logging.getLogger(__name__)

# The number of words that must be the same before a copy.
_SAME = 12
# How many words a copy proposes: more after each one that was right from start to end. A check of 8 words costs little more than one of 4.
_WIDTHS = (7, 15, 47)
# After a copy that was wrong at once, the accelerator guesses for this number of steps.
_PAUSE = 8
# The accelerators that can take words that they did not guess.
_DRAFTERS = frozenset({"mtp_base", "qwen3_5_mtp", "gemma4_assistant"})
_WEIGHTS = np.uint64(0x9E3779B97F4A7C15) ** np.arange(1, _SAME + 1, dtype=np.uint64)


class Copies:
    """The text of one request, and where each group of words was seen last."""

    def __init__(self, text: Iterable[int]) -> None:
        self._text: list[int] = []
        self._seen: dict[int, int] = {}
        self._after: int | None = None
        self._whole = self._pause = 0
        self.add(text)

    def add(self, words: Iterable[int]) -> None:
        start = max(len(self._text) - _SAME + 1, 0)
        self._text.extend(words)
        fresh = np.array(self._text[start:], dtype=np.uint64)
        if len(fresh) < _SAME:
            return
        keys = np.lib.stride_tricks.sliding_window_view(fresh, _SAME) @ _WEIGHTS
        for end, key in enumerate(keys.tolist(), start + _SAME):
            self._after = self._seen.get(key)
            self._seen[key] = end

    def next_words(self) -> list[int]:
        """The words that followed the last ones, the last time that they were written."""
        if self._pause:
            self._pause -= 1
            return []
        if self._after is None:
            return []
        return self._text[self._after : self._after + _WIDTHS[min(self._whole, len(_WIDTHS) - 1)]]

    def learn(self, proposed: int, kept: int) -> None:
        self._whole = self._whole + 1 if kept == proposed else 0
        if not kept:
            self._pause = _PAUSE


def install_in_mlx_vlm() -> None:
    batch = engine_mtp.batch_of_mlx_vlm()
    try:
        answers = importlib.import_module("mlx_vlm.generate.ar")
        _give_the_text(answers.PromptProcessingBatch, answers.SpeculativeGenerationBatch)
        _copy_when_possible(batch)
    except (ImportError, AttributeError):
        logger.warning("A passage that is written again is guessed word by word: this mlx-vlm works in another way.")


def _give_the_text(reader: Any, writer: Any) -> None:
    generate, start = reader.generate, writer._ensure_batch_state

    def _generate(self: Any, *given: Any, **options: Any) -> Any:
        whole = [meta and meta.get("full_input_ids") for meta in self._apc_meta]
        group = generate(self, *given, **options)
        if self.draft_kind == "mtp":
            group.texts = whole if whole and all(whole) else group.prompt_tokens.tolist()
        return group

    def _start(self: Any) -> None:
        start(self)
        texts = vars(self).pop("texts", None)
        if texts and isinstance(self._batch_state, engine_mtp.batch_of_mlx_vlm()):
            for row, text in zip(self._batch_state.rows, texts, strict=True):
                row.copies = Copies([*text, row.bonus])

    reader.generate, writer._ensure_batch_state = _generate, _start


def _copy_when_possible(batch: Any) -> None:
    step = batch.step

    def _step(self: Any, budgets: Any, positions: Any, thinking_budget_criteria: Any = None) -> Any:
        rows = list(self.rows)
        given = budgets, positions, thinking_budget_criteria
        answers = _copy(self, step, *given) or step(self, *given)
        for row, answer in zip(rows, answers, strict=True):
            if hasattr(row, "copies"):
                row.copies.add(answer)
        return answers

    batch.step = _step


def _copy(batch: Any, step: Any, budgets: Any, *given: Any) -> Any:
    """The step with a copy, or None when there is nothing to copy. With several requests, each one would need its own number of words."""
    row = batch.rows[0]
    copies, draft = getattr(row, "copies", None), row.draft
    is_alone = len(batch.rows) == 1 and batch.requested_block_size is None and engine_mtp.can_rest(batch)
    if copies is None or not is_alone or engine_guesses.kind_of(batch.draft) not in _DRAFTERS:
        return None
    words = copies.next_words()[: budgets[0] - 1]
    if not words:
        return None
    if engine_mtp.is_resting(batch):
        return engine_mtp.rest(batch, budgets, *given, is_last=True)
    # What the accelerator guessed ahead is not used, and it has read nothing of the copy yet.
    for name, value in {"_seed_token": None, "_seed_hidden": None, "_round_appended": 0}.items():
        if hasattr(draft, name):
            setattr(draft, name, value)
    vars(draft)["draft_block"] = lambda *_given, **_options: mx.array([words], dtype=batch.dtype)
    try:
        answers = engine_guesses.step_of(batch, len(words) + 1, step, budgets, *given)
    finally:
        del vars(draft)["draft_block"]
    copies.learn(len(words), len(answers[0]) - 1)
    return answers
