"""MLX-292: the text engine asks for the score of a token together with it, and no longer waits for the next token."""

from __future__ import annotations

import importlib
import logging
from types import SimpleNamespace

import numpy
import pytest

from orchestrator import engine_scores

pytestmark = pytest.mark.ticket("MLX-292")


@pytest.fixture
def engine(monkeypatch):
    """The batch of mlx-lm, with a GPU that is replaced: ``launched`` is what it was asked for."""
    fake = SimpleNamespace(launched=[], best=[])

    class GenerationBatch:
        def __init__(self):
            self._next_tokens, self._next_logprobs = numpy.array([2, 0]), []

        def _step(self):
            given, self._next_logprobs = self._next_logprobs, list(numpy.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
            return "tokens", given

    def _format_top_logprobs(logprobs, top_n, tokenizer):
        fake.best.append(logprobs)
        return top_n, tokenizer

    fake.batch, fake.server = GenerationBatch, SimpleNamespace(_format_top_logprobs=_format_top_logprobs)
    fake.modules = {
        "mlx.core": SimpleNamespace(async_eval=fake.launched.append),
        "mlx_lm.generate": SimpleNamespace(GenerationBatch=GenerationBatch),
    }
    monkeypatch.setattr(engine_scores.importlib, "import_module", fake.modules.__getitem__)
    return fake


@pytest.mark.ac("MLX-292:AC1")
def test_the_score_of_each_request_is_asked_with_its_token(engine):
    engine_scores.install_in_mlx_lm(engine.server)
    batch = engine.batch()

    assert batch._step() == ("tokens", [])
    assert [scores[token].item() for scores, token in zip(batch._next_logprobs, [2, 0], strict=True)] == [3.0, 4.0]
    assert engine.launched == [batch._next_logprobs]


@pytest.mark.ac("MLX-292:AC2")
def test_the_best_words_still_come_from_all_the_scores(engine):
    engine_scores.install_in_mlx_lm(engine.server)
    batch = engine.batch()
    batch._step()

    assert engine.server._format_top_logprobs(batch._next_logprobs[1], 2, tokenizer="t") == (2, "t")
    engine.server._format_top_logprobs("the scores of a request served alone", 1, "t")
    assert engine.best[0].tolist() == [4.0, 5.0, 6.0] and engine.best[1] == "the scores of a request served alone"


@pytest.mark.ac("MLX-292:AC3")
@pytest.mark.parametrize("change", ["gone", "step", "best"])
def test_another_mlx_lm_is_left_as_it_is(engine, change, caplog):
    if change == "gone":
        del engine.modules["mlx_lm.generate"].GenerationBatch
    elif change == "step":
        engine.batch._step = lambda self, more: None
    else:
        engine.server._format_top_logprobs = lambda words: None
    step, best = engine.batch._step, engine.server._format_top_logprobs

    with caplog.at_level(logging.WARNING):
        engine_scores.install_in_mlx_lm(engine.server)

    assert (engine.batch._step, engine.server._format_top_logprobs) == (step, best) and "ordinary speed" in caplog.text


@pytest.mark.ac("MLX-292:AC2")
def test_the_real_engine_gives_the_same_scores(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    if getattr(mx, "__file__", None) is None or not mx.metal.is_available():
        pytest.skip("needs the GPU of a Mac")
    generate = importlib.import_module("mlx_lm.generate")
    from mlx_lm import server
    from mlx_lm.models import llama

    mx.random.seed(292)
    model = llama.Model(llama.ModelArgs(
        model_type="llama", hidden_size=32, num_hidden_layers=2, intermediate_size=64, num_attention_heads=4,
        rms_norm_eps=1e-5, vocab_size=50,
    ))
    words = SimpleNamespace(convert_ids_to_tokens=str)

    def answers():
        batch = generate.BatchGenerator(model, stream=mx.default_stream(mx.default_device()))
        batch.insert([[1, 2, 3], [4, 5]], max_tokens=[6, 9])  # One ends before the other.
        given = []
        while found := batch.next_generated():
            given += [
                (one.uid, one.token, one.logprobs[one.token].item(), server._format_top_logprobs(one.logprobs, 3, words))
                for one in found
            ]
        batch.close()
        return given

    monkeypatch.setattr(generate.GenerationBatch, "_step", generate.GenerationBatch._step)
    monkeypatch.setattr(server, "_format_top_logprobs", server._format_top_logprobs)
    before = answers()
    engine_scores.install_in_mlx_lm(server)

    assert len(before) == 15 and answers() == before
