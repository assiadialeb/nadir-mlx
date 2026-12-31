"""The first word of an answer sooner, in the server of mlx-vlm (MLX-289).

The server cuts a question into pieces, and each piece costs a pass of the GPU of its own, even for a few tokens. It
also keeps the state of the model after a few tokens, although reading them again takes less time than keeping it.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
from typing import Any

logger = logging.getLogger(__name__)

# Under this length, a beginning is read again faster than it is kept and found.
_FEWEST_KEPT = 64
# The end of a question is read together with its last token, that gives the first word.
_LAST_TOKENS = 32
# A piece may be this much longer than asked, so that no short one is left after it.
_LONGER = 1.25
# These models read fast: larger pieces, and fewer copies of the state between them (MLX-302).
_FAST_READERS, _LARGE_PIECE, _USUAL_PIECE = "qwen4", 4096, 2048
# While an answer is written, the server reads 256 tokens at a time, for all the new questions together. For these models,
# four times as many take hardly longer: the questions wait less, and the answer is held up less often (MLX-310).
_PIECE_BETWEEN_WORDS = 1024


def choose_pieces(model_type: str | None, asked: str | None) -> dict[str, str]:
    """The settings of mlx-vlm for the size of the pieces. ``asked`` is the choice of the user, that is always followed."""
    is_fast = (model_type or "").startswith(_FAST_READERS)
    size = int(asked) if asked else _LARGE_PIECE if is_fast else _USUAL_PIECE
    if size <= _USUAL_PIECE:
        return {}
    # Each kept state ends a piece: they must not be closer than the pieces are long.
    return {"PREFILL_STEP_SIZE": str(size), "APC_CHECKPOINT_INTERVAL_TOKENS": str(size)}


def install_in_mlx_vlm(model_type: str | None = None) -> None:
    try:
        engine = importlib.import_module("mlx_vlm.generate.ar")
        batch, generator = engine.PromptProcessingBatch, engine.BatchGenerator
        coordinator = importlib.import_module("mlx_vlm.apc_coordinator").APCCoordinator
        needs_processing, prompt_step, lengths = batch.needs_processing, batch.prompt_step, coordinator.checkpoint_lengths
        alone = needs_processing, prompt_step, batch._next_apc_checkpoint_column
        expected = {**dict.fromkeys(alone, ["self"]), generator._prefill_chunk_size: ["self", "batch_size", "fallback"]}
        if any(list(inspect.signature(one).parameters) != names for one, names in expected.items()):
            raise AttributeError("signature")
    except (ImportError, AttributeError):
        logger.warning("The first word of an answer comes at its ordinary speed: this mlx-vlm works in another way.")
        return

    def _needs_processing(self: Any) -> bool:
        if not needs_processing(self):
            return False
        is_end = self._inputs_embeds.shape[1] <= _LAST_TOKENS and not any(self._right_pad_per_row or ())
        return not is_end or self._next_apc_checkpoint_column() is not None

    def _prompt_step(self: Any) -> int:
        usual = self.prefill_step_size
        if usual is None:
            return prompt_step(self)
        stop = self._next_apc_checkpoint_column()
        left = self._inputs_embeds.shape[1] - 1 if stop is None else stop - self._processed_prompt_columns
        if usual < left <= usual * _LONGER:
            self.prefill_step_size = left
        try:
            return prompt_step(self)
        finally:
            self.prefill_step_size = usual

    def _checkpoint_lengths(self: Any, *given: Any, **options: Any) -> list[int]:
        return [length for length in lengths(self, *given, **options) if length >= _FEWEST_KEPT]

    batch.needs_processing, batch.prompt_step, coordinator.checkpoint_lengths = _needs_processing, _prompt_step, _checkpoint_lengths
    if (model_type or "").startswith(_FAST_READERS):
        generator._prefill_chunk_size = _larger_between_words(generator._prefill_chunk_size)


def _larger_between_words(usual: Any) -> Any:
    @functools.wraps(usual)
    def _prefill_chunk_size(self: Any, batch_size: int, *, fallback: int | None = None) -> int | None:
        size = usual(self, batch_size, fallback=fallback)
        asked = fallback if self.prefill_step_size is None else self.prefill_step_size
        if size is None or not len(self._generation_batch):
            return size
        return max(1, min(asked, _PIECE_BETWEEN_WORDS) // batch_size)

    return _prefill_chunk_size
