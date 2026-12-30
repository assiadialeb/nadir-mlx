"""Let the accelerator of fast generation (MTP) rest (MLX-215), and never use it for a JSON format (MLX-257).

It proposes the next tokens of each request, one request after the other: with many, this takes longer than it gains. ``engine_guesses``
says when. The model then goes on alone, with the same weights and in the same group, so the change is immediate in both directions.
Alone, it starts the next token of each request before the last one is read: the GPU never waits.
"""

from __future__ import annotations

import copy
import importlib
import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    import mlx.core as mx

MODULE = "mlx_vlm.speculative.mtp"
# What a resting accelerator did not read is kept in memory: about 20 KB for each token.
_MOST_MISSED = 256
_STEP = ["self", "budgets", "positions", "thinking_budget_criteria"]


class _Resting:
    """Stands for the accelerator of one request: proposes nothing, and notes what it will have to read."""

    def __init__(self, draft: Any) -> None:
        self.draft = draft
        self.accept_lens: list[float] = []
        self._missed: list[tuple[mx.array, int]] = []
        # The others look at the memory of the model, and miss nothing.
        self._must_read = hasattr(draft, "accept_verified_tokens")

    def __getattr__(self, name: str) -> Any:
        return getattr(self.draft, name)

    def draft_block(self, _bonus: Any, _hidden: Any, _cache: Any, _size: int, _sampler: Any, dtype: Any, **_options: Any) -> mx.array:
        import mlx.core as mx

        return mx.zeros((1, 0), dtype=dtype)

    def accept_verified_tokens(
        self, hidden: mx.array, _proposed: Any, _accepted: int, tokens: list[int], *how: Any, **options: Any,
    ) -> None:
        if not self._must_read:
            return
        self._missed.append((hidden[:, :1], tokens[-1]))
        self._how = how, options
        if len(self._missed) == _MOST_MISSED:
            self.catch_up()

    def set_shared_kv(self, *given: Any, **options: Any) -> None:
        """When it must read, its place in the text is the one of the first token that it did not read."""
        if not self._must_read:
            self.draft.set_shared_kv(*given, **options)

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


class _Ahead(NamedTuple):
    """The next token of each request, that the GPU computes. The memory of the model already holds the one before."""

    check: Any
    tokens: mx.array


def rest(batch: Any, budgets: list[int], places: list[int], criteria: Any, *, is_last: bool = False) -> list[list[int]]:
    """What ``MTPBatch.step`` does, without the accelerator. ``is_last``: it comes back at the next step."""
    rounds = importlib.import_module(MODULE)
    for row in batch.rows:
        if not isinstance(row.draft, _Resting):
            row.draft = _Resting(row.draft)
            rounds._release_shared_kv(row.draft.draft)
    now = vars(batch).pop("ahead", None) or _launch(rounds, batch, [[row.bonus] for row in batch.rows], places)
    now.check.commit(batch.model, batch.cache, [0] * len(batch.rows), 1)
    if not is_last:
        # Who keeps a part of this memory makes the engine copy it, instead of adding a token to it.
        now.check.shared_kv_states, now.check.committed_shared_kv = {}, None
    if not is_last and min(budgets) > 1:
        batch.ahead = _launch(rounds, batch, now.tokens, [place + 1 for place in places])
    found = now.tokens.tolist()
    _, answers = rounds._apply_thinking_budget([0] * len(found), found, criteria, list(range(len(found))), uniform=False)
    if [list(answer) for answer in answers] != found:
        forget_ahead(batch)
    for index, (row, answer) in enumerate(zip(batch.rows, answers, strict=True)):
        hidden = now.check.hidden[index : index + 1]
        row.bonus = answer[-1]
        row.position += 1
        row.draft.accept_verified_tokens(
            hidden, None, 0, answer, batch.sampler, batch.dtype, **rounds._mtp_draft_kwargs(row.draft, batch.greedy, batch.sampler),
        )
        if is_last:
            _come_back(rounds, batch, index, now.check)
    return answers


def _launch(rounds: Any, batch: Any, tokens: Any, places: list[int]) -> _Ahead:
    import mlx.core as mx

    if batch.rope_deltas is not None:
        batch.model._rope_deltas, batch.model._position_ids = batch.rope_deltas, None
    check = rounds._mtp_verify_target(batch.model, mx.array(tokens, batch.dtype), batch.cache, batch.sampler, sample_target_tokens=batch.greedy)
    found = check.target_tokens
    if found is None:
        scores = rounds._mtp_logits_from_hidden(batch.model, check.hidden)
        found = scores.argmax(axis=-1) if batch.greedy else drawn(scores, batch.sampler, [0] * len(places), places)
    mx.async_eval(found, check.hidden)
    return _Ahead(check, found)


def drawn(scores: Any, sampler: Any, row_ids: list[int], base_positions: list[int]) -> Any:
    """The tokens of all the places at once. What is drawn only depends on the place in the text."""
    count = scores.shape[1]
    chances = (scores - scores.logsumexp(axis=-1, keepdims=True)).flatten(0, 1)
    rows = [row for row in row_ids for _ in range(count)]
    positions = [start + place for start in base_positions for place in range(count)]
    return sampler.sample_target(chances, row_ids=rows, positions=positions).reshape(-1, count)


def _come_back(rounds: Any, batch: Any, index: int, check: Any) -> None:
    row, committed = batch.rows[index], check.committed_shared_kv
    row.rng.draft_call(row.draft.catch_up)
    row.draft = row.draft.draft
    row.hidden = rounds._mtp_draft_hidden(batch.model, check.hidden[index : index + 1])
    padding = None if committed is not None else rounds._batch_cache_left_padding(batch.cache)
    batch._bind_shared(row, check.shared_kv_states if committed is None else committed, index, padding)


def is_resting(batch: Any) -> bool:
    return any(isinstance(row.draft, _Resting) for row in batch.rows)


def can_rest(batch: Any) -> bool:
    """When a draw changes the next one, the tokens must come one after the other."""
    return batch.greedy or batch.positioned


def forget_ahead(batch: Any) -> None:
    ahead = vars(batch).pop("ahead", None)
    if ahead is not None:
        ahead.check.abort()


def watch_the_group(batch: Any) -> None:
    def _first(method: Callable[..., Any]) -> Callable[..., Any]:
        def _changed(self: Any, *given: Any) -> Any:
            for group in (self, *given):
                if isinstance(group, batch):
                    forget_ahead(group)
            return method(self, *given)

        return _changed

    for name in ("snapshot", "extend", "filter"):
        setattr(batch, name, _first(getattr(batch, name)))


def batch_of_mlx_vlm() -> Any | None:
    """The class that runs fast generation, or None when this mlx-vlm works in another way."""
    try:
        batch = importlib.import_module(MODULE).MTPBatch
        return batch if list(inspect.signature(batch.step).parameters) == _STEP else None
    except (ImportError, AttributeError):
        return None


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
