"""The accelerator (MTP) can rest while the model writes alone (MLX-215, MLX-290)."""

from __future__ import annotations

import inspect
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import mlx.core
import numpy
import pytest

from orchestrator import engine_mtp

# Without MLX, as on Linux, conftest puts a mock in its place. For these arrays, numpy does the same work.
mx = numpy if isinstance(mlx.core, MagicMock) else mlx.core

pytestmark = pytest.mark.ticket("MLX-215")


class Draft:
    """The accelerator of one request: it must read each token once, in order."""

    depth = 1

    def __init__(self):
        self.read, self.seen = [], []

    def accept_verified_tokens(self, hidden, proposed, accepted, tokens, _sampler, _dtype):
        assert hidden.shape[1] >= accepted + 1
        self.read += [*proposed[0, :accepted].tolist(), tokens[-1]]

    def set_shared_kv(self, shared):
        self.seen.append(shared)


class Looker:
    """The accelerator of Gemma: it reads nothing, and looks at the memory of the model."""

    set_shared_kv, __init__ = Draft.set_shared_kv, Draft.__init__


class Check:
    """What the model computes for one token of each request. The next token is always the one before, plus one."""

    def __init__(self, cache, tokens, are_given):
        self.cache, self.given = cache, mx.array(tokens)
        self.hidden = mx.zeros((len(tokens), 1, 4))
        self.target_tokens = self.given + 1 if are_given else None
        self.shared_kv_states, self.committed_shared_kv = {"memory": cache}, None
        cache.append(self.given)

    def commit(self, _model, cache, accepted, size):
        assert cache is self.cache and set(accepted) == {0} and size == 1
        self.is_kept = True

    def abort(self):
        assert self.cache.pop() is self.given


def _rounds():
    """The parts of ``mlx_vlm.speculative.mtp`` that are used."""
    module = ModuleType(engine_mtp.MODULE)
    module.are_given, module.launched = True, []
    module._release_shared_kv = lambda draft: draft.seen.clear()
    module._mtp_draft_kwargs = lambda *_given: {}
    module._mtp_draft_hidden = lambda _model, hidden: hidden
    module._batch_cache_left_padding = lambda _cache: "padding"

    def _mtp_verify_target(_model, tokens, cache, _sampler, sample_target_tokens):
        module.launched.append(tokens.tolist())
        return Check(cache, tokens, sample_target_tokens and module.are_given)

    def _apply_thinking_budget(accepted, tokens, criteria, rows, uniform):
        assert not uniform and len(accepted) == len(rows)
        return accepted, [[criteria] if criteria else one for one in tokens]

    module._mtp_verify_target, module._apply_thinking_budget = _mtp_verify_target, _apply_thinking_budget
    module._mtp_logits_from_hidden = lambda _model, hidden: mx.zeros((*hidden.shape[:2], 8))
    return module


class Batch:
    """The parts of ``MTPBatch`` that are used."""

    greedy, positioned, sampler, dtype, rope_deltas = True, False, None, mx.int32, None

    def __init__(self, count, kind=Draft):
        self.model, self.cache = SimpleNamespace(), []
        rng = SimpleNamespace(draft_call=lambda work, *given: work(*given))
        self.rows = [SimpleNamespace(draft=kind(), bonus=10 * index, position=5, rng=rng) for index in range(count)]

    @staticmethod
    def _bind_shared(row, shared, index, padding):
        assert padding == "padding"
        row.draft.set_shared_kv((shared, index))

    def snapshot(self, _index):
        return len(self.cache)

    filter = snapshot

    def extend(self, other):
        return len(self.cache), len(other.cache)


@pytest.fixture()
def rounds(monkeypatch):
    monkeypatch.setattr(mlx, "core", mx)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setattr(mx, "async_eval", lambda *_arrays: None, raising=False)
    module = _rounds()
    monkeypatch.setitem(sys.modules, engine_mtp.MODULE, module)
    return module


def go(batch, times, *, budget=99, criteria=None, **options):
    return [engine_mtp.rest(batch, [budget] * len(batch.rows), [0] * len(batch.rows), criteria, **options) for _ in range(times)]


@pytest.mark.ticket("MLX-290")
@pytest.mark.ac("MLX-290:AC3")
def test_at_rest_the_next_token_starts_before_the_last_one_is_read(rounds):
    pair = Batch(2)

    assert go(pair, 3) == [[[1], [11]], [[2], [12]], [[3], [13]]]
    assert rounds.launched == [[[0], [10]], [[1], [11]], [[2], [12]], [[3], [13]]]
    assert [(row.bonus, row.position) for row in pair.rows] == [(3, 8), (13, 8)]
    assert engine_mtp.is_resting(pair)


@pytest.mark.ac("AC3")
@pytest.mark.parametrize("rest", [1, 5, engine_mtp._MOST_MISSED + 3])
def test_ac3_a_request_continues_when_the_mode_changes(rounds, rest):
    pair = Batch(2)
    first = pair.rows[0]
    go(pair, rest)
    assert first.draft.depth == 1 and first.draft.draft.seen == []
    go(pair, 1, is_last=True)

    assert isinstance(first.draft, Draft) and not engine_mtp.is_resting(pair)
    assert first.draft.read == list(range(1, first.bonus + 1)) and first.bonus == rest + 1
    assert [len(row.draft.seen) for row in pair.rows] == [1, 1]
    assert len(pair.cache) == rest + 1 and not hasattr(pair, "ahead")


@pytest.mark.ticket("MLX-290")
def test_an_accelerator_that_only_looks_at_the_memory_misses_nothing(rounds):
    alone = Batch(1, Looker)
    go(alone, 3)
    assert alone.rows[0].draft._missed == []
    alone.rows[0].draft.set_shared_kv("newer")
    go(alone, 1, is_last=True)

    assert isinstance(alone.rows[0].draft, Looker) and alone.rows[0].draft.seen == ["newer", ({"memory": alone.cache}, 0)]


def test_what_is_missed_does_not_fill_the_memory(rounds):
    alone = Batch(1)
    go(alone, engine_mtp._MOST_MISSED + 1)
    resting = alone.rows[0].draft
    assert (len(resting.draft.read), len(resting._missed)) == (engine_mtp._MOST_MISSED, 1)


@pytest.mark.ticket("MLX-290")
@pytest.mark.ac("MLX-290:AC4")
def test_a_group_that_changes_forgets_the_token_that_it_started(rounds):
    kind = type("MTPBatch", (Batch,), {name: getattr(Batch, name) for name in ("snapshot", "extend", "filter")})
    engine_mtp.watch_the_group(kind)
    one, other = kind(1), kind(2)
    go(one, 2)
    go(other, 1)
    assert (len(one.cache), len(other.cache)) == (3, 2)

    assert one.extend(other) == (2, 1)
    assert go(one, 1) == [[[3]]]  # It starts again from the last sure token.
    assert one.filter([0]) == 3 and one.snapshot(0) == 3


@pytest.mark.ticket("MLX-290")
@pytest.mark.ac("MLX-290:AC4")
def test_the_end_of_the_thoughts_can_change_a_token(rounds):
    alone = Batch(1)

    assert go(alone, 1, criteria=7) == [[[7]]] and len(alone.cache) == 1
    assert go(alone, 1) == [[[8]]]


@pytest.mark.ticket("MLX-290")
def test_the_last_token_of_an_answer_starts_nothing_more(rounds):
    alone = Batch(1)
    alone.rope_deltas = "shift"
    go(alone, 1, budget=1)

    assert len(rounds.launched) == 1 and alone.model._rope_deltas == "shift"


@pytest.mark.ticket("MLX-290")
@pytest.mark.ac("MLX-290:AC4")
def test_the_tokens_are_drawn_when_the_model_only_gives_its_scores(rounds, monkeypatch):
    rounds.are_given = False
    assert go(Batch(2), 1) == [[[0], [0]]]

    asked = []
    monkeypatch.setattr(engine_mtp, "drawn", lambda _scores, _sampler, rows, places: asked.append((rows, places)) or mx.array([[4], [5]]))
    drawing = Batch(2)
    drawing.greedy, drawing.positioned = False, True

    assert engine_mtp.can_rest(drawing) and go(drawing, 1) == [[[4], [5]]]
    assert asked == [([0, 0], [0, 0]), ([0, 0], [1, 1])]


@pytest.mark.ticket("MLX-290")
@pytest.mark.ac("MLX-290:AC4")
def test_what_is_drawn_depends_on_the_place_in_the_text(monkeypatch):
    monkeypatch.setattr(mlx, "core", mx)
    asked = {}
    sampler = SimpleNamespace(sample_target=lambda chances, **places: asked.update(places, chances=chances) or mx.arange(6))
    scores = type("Scores", (numpy.ndarray,), {
        "logsumexp": lambda self, axis, keepdims: numpy.log(numpy.exp(self).sum(axis=axis, keepdims=keepdims)),
        "flatten": lambda self, *_axes: self.reshape(-1, self.shape[-1]),
    })
    words = engine_mtp.drawn(numpy.zeros((2, 3, 4)).view(scores), sampler, [0, 1], [5, 9])

    assert words.tolist() == [[0, 1, 2], [3, 4, 5]] and asked["chances"].shape == (6, 4)
    assert (asked["row_ids"], asked["positions"]) == ([0, 0, 0, 1, 1, 1], [5, 6, 7, 9, 10, 11])
    assert numpy.allclose(numpy.exp(asked["chances"]).sum(axis=-1), 1)


@pytest.mark.ac("AC4")
def test_ac4_the_installed_engine_has_what_is_changed():
    mtp = pytest.importorskip(engine_mtp.MODULE)
    base = pytest.importorskip("mlx_vlm.speculative.drafters.mtp_base")
    assert list(inspect.signature(mtp.MTPBatch.step).parameters) == engine_mtp._STEP
    source = inspect.getsource(mtp.MTPBatch)
    assert all(name in source for name in ("self.block_size", "row.draft.draft_block", "accept_verified_tokens", "def _bind_shared("))
    assert all(hasattr(mtp, name) for name in (
        "_mtp_verify_target", "_mtp_logits_from_hidden", "_mtp_draft_hidden", "_mtp_draft_kwargs", "_apply_thinking_budget",
        "_release_shared_kv", "_batch_cache_left_padding",
    ))
    assert "def accept_verified_tokens(" in inspect.getsource(base)


# --- A JSON format (MLX-257) ---


class Worker:
    """``ResponseGenerator`` of mlx-vlm: it refuses a format with an accelerator, then makes one group by key."""

    def __init__(self, draft="accelerator"):
        self.draft_model, self.groups = draft, {}

    def generate(self, prompt, images=None, args=None):
        if self.draft_model is not None and args is not None and args.logits_processors is not None:
            raise ValueError("Structured response_format is not supported with speculative decoding.")
        request = SimpleNamespace(prompt=prompt, args=args)
        key = self._batch_key(request)
        group = self.groups.setdefault(key, None) or self._new_batch(args)
        self.groups[key] = group
        group.requests.append((prompt, args and args.logits_processors))

    def _batch_key(self, request):
        return (getattr(request.args, "temperature", 1),)

    def _new_batch(self, _args):
        return SimpleNamespace(draft_model=self.draft_model, draft_kind="mtp", requests=[])


@pytest.fixture()
def worker_kind():
    kind = type("ResponseGenerator", (Worker,), dict(vars(Worker)))
    engine_mtp.answer_json_without_draft_in_mlx_vlm(SimpleNamespace(ResponseGenerator=kind))
    return kind


def _asks(processors=None):
    return SimpleNamespace(temperature=0, logits_processors=processors)


@pytest.mark.ticket("MLX-257")
@pytest.mark.ac("MLX-257:AC1")
@pytest.mark.ac("MLX-257:AC2")
def test_a_json_format_has_its_own_group_without_the_accelerator(worker_kind):
    worker, asked = worker_kind(), _asks(["json"])
    worker.generate("text", args=_asks())
    worker.generate("json", None, asked)
    worker.generate("more text", args=_asks())
    worker.generate("more json", args=_asks(["other json"]))
    worker.generate("nothing chosen")
    fast, plain, _default = worker.groups.values()
    assert (fast.draft_model, fast.draft_kind) == ("accelerator", "mtp")
    assert fast.requests == [("text", None), ("more text", None)]
    assert (plain.draft_model, plain.draft_kind) == (None, None)
    assert plain.requests == [("json", ["json"]), ("more json", ["other json"])]
    assert vars(asked) == vars(_asks(["json"]))  # The server reads it again to write the answer.


@pytest.mark.ticket("MLX-257")
@pytest.mark.ac("MLX-257:AC2")
def test_without_an_accelerator_nothing_changes(worker_kind):
    worker = worker_kind(draft=None)
    worker.generate("text", args=_asks())
    worker.generate("json", args=_asks(["json"]))
    assert [group.requests for group in worker.groups.values()] == [[("text", None), ("json", ["json"])]]


@pytest.mark.ticket("MLX-257")
@pytest.mark.ac("MLX-257:AC3")
def test_the_installed_engine_makes_its_groups_the_same_way():
    generation = pytest.importorskip("mlx_vlm.server.generation")
    worker = generation.ResponseGenerator
    assert "args" in inspect.signature(worker.generate).parameters
    assert list(inspect.signature(worker._batch_key).parameters) == ["self", "request"]
    assert list(inspect.signature(worker._new_batch).parameters) == ["self", "args"]
    # The accelerator of a group is read again for each prompt, and the key is made before the group.
    batch = inspect.getsource(sys.modules[generation.BatchGenerator.__module__].BatchGenerator)
    assert 'draft_model=getattr(self, "draft_model", None)' in batch
    run = inspect.getsource(worker._run_batches)
    assert run.index("self._batch_key(request)") < run.index("self._start_batch_request(request")
