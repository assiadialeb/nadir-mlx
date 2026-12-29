"""Use fast generation (MTP) only while few requests run together (MLX-215), and never for a JSON format (MLX-257).

The accelerator of mlx-vlm proposes the next tokens of each request, one request after the other: with many, this takes longer than it gains.
Here it then rests. The model goes on alone, with the same weights and in the same group, so the change is immediate in both directions.
"""

from __future__ import annotations

import copy
import importlib
import inspect
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import mlx.core as mx

logger = logging.getLogger(__name__)

FLAG = "mtp-rests-from"
# From how many requests at once, for the families that were measured with an accelerator that rests.
_RESTS_FROM = {"qwen4_vlm": 8}
# What a resting accelerator did not read is kept in memory: about 20 KB for each token.
_MOST_MISSED = 256
_STEP = ["self", "budgets", "positions", "thinking_budget_criteria"]


class _Resting:
    """Stands for the accelerator of one request: proposes nothing, and notes what it will have to read."""

    def __init__(self, draft: Any) -> None:
        self.draft = draft
        self.accept_lens: list[float] = []
        self._missed: list[tuple[mx.array, int]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.draft, name)

    def draft_block(self, _bonus: Any, _hidden: Any, _cache: Any, _size: int, _sampler: Any, dtype: Any, **_options: Any) -> mx.array:
        import mlx.core as mx

        return mx.zeros((1, 0), dtype=dtype)

    def accept_verified_tokens(
        self, hidden: mx.array, _proposed: Any, _accepted: int, tokens: list[int], *how: Any, **options: Any,
    ) -> None:
        self._missed.append((hidden[:, :1], tokens[-1]))
        self._how = how, options
        if len(self._missed) == _MOST_MISSED:
            self.catch_up()

    def set_shared_kv(self, *_given: Any, **_options: Any) -> None:
        """Its place in the text is the one of the first token that it did not read."""

    def catch_up(self) -> None:
        """Read at once all that was missed."""
        import mlx.core as mx

        if self._missed:
            hidden, tokens = zip(*self._missed, strict=True)
            self._missed = []
            how, options = self._how
            before = mx.array([tokens[:-1]], dtype=how[1])
            self.draft.accept_verified_tokens(
                mx.concatenate(hidden, axis=1), before, len(tokens) - 1, [tokens[-1]], *how, **options,
            )


def flags(model_name: str, advanced: dict[str, Any]) -> dict[str, int | None]:
    from orchestrator.model_registry import resolve_registry_family

    is_fast = advanced.get("draft_kind") == "mtp"
    return {FLAG: _RESTS_FROM.get(resolve_registry_family(model_name) or "") if is_fast else None}


def batch_of_mlx_vlm() -> Any | None:
    """The class that runs fast generation, or None when this mlx-vlm works in another way."""
    try:
        batch = importlib.import_module("mlx_vlm.speculative.mtp").MTPBatch
        return batch if list(inspect.signature(batch.step).parameters) == _STEP else None
    except (ImportError, AttributeError):
        return None


def install_in_mlx_vlm(rests_from: int) -> None:
    batch = batch_of_mlx_vlm()
    if batch is None:
        logger.warning("Fast generation (MTP) stays on when many requests run together: this mlx-vlm works in another way.")
        return
    step = batch.step

    def _step(self: Any, *given: Any, **options: Any) -> Any:
        is_crowded = len(self.rows) >= rests_from
        for row in self.rows:
            if is_crowded and not isinstance(row.draft, _Resting):
                row.draft = _Resting(row.draft)
            elif not is_crowded and isinstance(row.draft, _Resting):
                row.rng.draft_call(row.draft.catch_up)
                row.draft = row.draft.draft
        size = self.block_size
        self.block_size = 1 if is_crowded else size
        try:
            return step(self, *given, **options)
        finally:
            self.block_size = size

    batch.step = _step


def answer_json_without_draft_in_mlx_vlm(generation: Any) -> None:
    """Answer a JSON format without the accelerator, and the other requests with it.

    mlx-vlm refuses the format as soon as a model has an accelerator. But it runs several groups of requests
    at once, one for each way to choose the words: these requests get a group of their own.
    """
    worker = generation.ResponseGenerator
    generate, group_of, new_group = worker.generate, worker._batch_key, worker._new_batch
    asked = inspect.signature(generate)

    def _generate(self: Any, *given: Any, **options: Any) -> Any:
        call = asked.bind(self, *given, **options)
        args = call.arguments.get("args")
        if self.draft_model is not None and args is not None and args.logits_processors is not None:
            call.arguments["args"] = plain = copy.copy(args)
            plain.logits_processors, plain.without_draft = None, args.logits_processors
        return generate(*call.args, **call.kwargs)

    def _batch_key(self: Any, request: Any) -> Any:
        key, processors = group_of(self, request), getattr(request.args, "without_draft", None)
        if processors is None:
            return key
        request.args.logits_processors = processors
        return (*key, "without draft")

    def _new_batch(self: Any, args: Any) -> Any:
        group = new_group(self, args)
        if getattr(args, "without_draft", None) is not None:
            group.draft_model = group.draft_kind = None
        return group

    worker.generate, worker._batch_key, worker._new_batch = _generate, _batch_key, _new_batch
