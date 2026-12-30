"""The first word of an answer sooner, in the server of mlx-vlm (MLX-289).

The server cuts a question into pieces, and each piece costs a pass of the GPU of its own, even for a few tokens. It
also keeps the state of the model after a few tokens, although reading them again takes less time than keeping it.
"""

from __future__ import annotations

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


def install_in_mlx_vlm() -> None:
    try:
        batch = importlib.import_module("mlx_vlm.generate.ar").PromptProcessingBatch
        coordinator = importlib.import_module("mlx_vlm.apc_coordinator").APCCoordinator
        needs_processing, prompt_step, lengths = batch.needs_processing, batch.prompt_step, coordinator.checkpoint_lengths
        alone = needs_processing, prompt_step, batch._next_apc_checkpoint_column
        if any(list(inspect.signature(one).parameters) != ["self"] for one in alone):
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
