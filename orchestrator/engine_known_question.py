"""Let the accelerator of fast generation (MTP) know the question that it helps to answer (MLX-305).

It guesses better when it has read the text before. But mlx-vlm only gives it a question read in one piece, which is rare: the end of a
question is kept apart for the next message. Here the last tokens of the question reach it, however many pieces there were.
"""

from __future__ import annotations

import importlib
import inspect
import logging
from typing import Any

import mlx.core as mx

logger = logging.getLogger(__name__)

# Up to here, more tokens help. Each one is kept with the state of the model until the answer starts: 134 MB in all for Qwen4.
_MOST_KNOWN = 8192
_READ = "prefill_from_target_hidden"


def install_in_mlx_vlm() -> None:
    try:
        rounds = importlib.import_module("mlx_vlm.speculative.mtp")
        reader = importlib.import_module("mlx_vlm.generate.ar").PromptProcessingBatch
        kept = importlib.import_module("mlx_vlm.speculative.utils").SpeculativePrefill
        if not {"kwargs", "chunks", "context_limit"} <= vars(kept("mtp", None)).keys() or not hasattr(rounds, "_mtp_draft_kwargs"):
            raise AttributeError("SpeculativePrefill")
        _keep_the_question(reader)
        _read_the_question(rounds)
    except (ImportError, AttributeError):
        logger.warning("Fast generation guesses without knowing the question: this mlx-vlm works in another way.")


def _keep_the_question(reader: Any) -> None:
    prompt_step, generate = reader.prompt_step, reader.generate

    def _prompt_step(self: Any) -> int:
        kept, tokens = self._speculative_prefill, self._input_ids
        # Questions of several lengths may be filled at their end: their last tokens are not the last ones of the group.
        if self.draft_kind == "mtp" and hasattr(self.draft_model, _READ) and not any(self._right_pad_per_row or ()):
            kept.kwargs, kept.context_limit = {"return_hidden": True}, _MOST_KNOWN
        count = prompt_step(self)
        if count and kept.kwargs and self.draft_kind == "mtp":
            hidden = kept.chunks[-1][0]
            kept.chunks[-1] = [hidden, tokens[:, count - hidden.shape[1] : count]]
        return count

    def _generate(self: Any, *given: Any, **options: Any) -> Any:
        before = [chunk[1] for chunk in self._speculative_prefill.chunks] if self.draft_kind == "mtp" else []
        tokens = mx.concatenate([*before, self._input_ids], axis=1) if before else None
        group = generate(self, *given, **options)
        if tokens is not None:
            group.prompt_tokens = tokens[:, -_MOST_KNOWN:]
        return group

    reader.prompt_step, reader.generate = _prompt_step, _generate


def _read_the_question(rounds: Any) -> None:
    start = rounds.MTPBatch.__init__
    asked = inspect.signature(start)

    def _start(self: Any, *given: Any, **options: Any) -> None:
        start(self, *given, **options)
        call = asked.bind(self, *given, **options).arguments
        hidden, tokens = call["hidden"], call.get("prompt_tokens")
        if tokens is None:
            return
        for index, row in enumerate(self.rows):
            known, read = min(row.position, hidden.shape[1], tokens.shape[1]), getattr(row.draft, _READ, None)
            # When it is the whole question, mlx-vlm gave it already.
            if read is not None and 1 < known < row.position:
                row.rng.draft_call(
                    read, tokens[index : index + 1, -known:], hidden[index : index + 1, -known:], row.bonus, self.sampler, self.dtype,
                    **rounds._mtp_draft_kwargs(row.draft, self.greedy, self.sampler),
                )

    rounds.MTPBatch.__init__ = _start
