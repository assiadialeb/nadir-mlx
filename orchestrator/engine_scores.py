"""Text models, in the server of mlx-lm: the processor and the GPU work at the same time (MLX-292).

For each token, the server reads its score, even when nobody asked for it. It asks the GPU for this number after it
has launched the next token, so it waits for the whole of it before it can prepare the one after.
Here the number is asked together with its token: it is ready when the server reads it.
"""

from __future__ import annotations

import importlib
import inspect
import logging
from typing import Any

logger = logging.getLogger(__name__)


class Scores(tuple):
    """The scores of all the words for one token, and that of the chosen word. mlx computes a tuple as a whole."""

    def __new__(cls, scores: Any, chosen: Any) -> Scores:
        return super().__new__(cls, (scores, chosen))

    @property
    def all(self) -> Any:
        return super().__getitem__(0)

    def __getitem__(self, _token: Any) -> Any:
        """The server only asks for the score of the chosen word."""
        return super().__getitem__(1)


def install_in_mlx_lm(server: Any) -> None:
    try:
        launch, batch = importlib.import_module("mlx.core").async_eval, importlib.import_module("mlx_lm.generate").GenerationBatch
        step, best = batch._step, server._format_top_logprobs
        given = [*inspect.signature(step).parameters], [*inspect.signature(best).parameters][:1]
        if given != (["self"], ["logprobs"]):
            raise AttributeError("signature")
    except (ImportError, AttributeError):
        logger.warning("Text models answer at their ordinary speed: this mlx-lm works in another way.")
        return

    def _step(self: Any) -> Any:
        done = step(self)
        self._next_logprobs = [Scores(row, row[self._next_tokens[i]]) for i, row in enumerate(self._next_logprobs)]
        launch(self._next_logprobs)
        return done

    def _format_top_logprobs(logprobs: Any, *more: Any, **named: Any) -> Any:
        return best(logprobs.all if isinstance(logprobs, Scores) else logprobs, *more, **named)

    batch._step, server._format_top_logprobs = _step, _format_top_logprobs
