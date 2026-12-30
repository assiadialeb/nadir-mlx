"""MLX-305: the accelerator of fast generation reads the end of the question before it guesses."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from orchestrator import engine_known_question

pytestmark = pytest.mark.ticket("MLX-305")
WIDTH = 4


class Kept:
    """``SpeculativePrefill`` of mlx-vlm: what the model gave for each piece of the question."""

    def __init__(self, kind, drafter):
        self.kwargs, self.chunks, self.context_limit = {}, [], None

    def keep(self, hidden):
        self.chunks.append([hidden])
        extra = sum(chunk[0].shape[1] for chunk in self.chunks) - self.context_limit
        while extra > 0:
            first = self.chunks[0]
            length = first[0].shape[1]
            self.chunks[0] = [part[:, extra:] for part in first]
            if extra >= length:
                self.chunks.pop(0)
            extra -= length


def _hidden(tokens):
    return np.repeat(tokens[..., None], WIDTH, axis=2)


class Reader:
    """``PromptProcessingBatch``: reads a question in pieces. ``asked`` lists what it asks the model for."""

    piece = 10

    def __init__(self, tokens, kind="mtp", drafter=None, padding=None):
        self._input_ids, self.draft_kind, self._right_pad_per_row, self.asked = np.array(tokens), kind, padding, []
        self.draft_model = drafter or SimpleNamespace(prefill_from_target_hidden=None)
        self._speculative_prefill = Kept(kind, self.draft_model)

    def prompt_step(self):
        kept, count = self._speculative_prefill, min(self.piece, self._input_ids.shape[1] - 1)
        self.asked.append(kept.kwargs)
        if count and kept.kwargs:
            kept.keep(_hidden(self._input_ids[:, :count]))
        self._input_ids = self._input_ids[:, count:]
        return count

    def generate(self, sampler):
        chunks = [chunk[0] for chunk in self._speculative_prefill.chunks]
        hidden = np.concatenate([*chunks, _hidden(self._input_ids)], axis=1)[:, -(self._speculative_prefill.context_limit or 10**6):]
        return SimpleNamespace(hidden=hidden, prompt_tokens=self._input_ids)


class Draft:
    def __init__(self):
        self.read = []

    def prefill_from_target_hidden(self, tokens, hidden, bonus, sampler, dtype, greedy):
        assert (hidden[..., 0] == tokens).all()
        self.read.append((tokens.tolist()[0], bonus, greedy))


class Rounds:
    """``MTPBatch``: as in mlx-vlm, a question that is there in full is read at once."""

    def __init__(self, model, draft, cache, hidden, bonus, block_size, sampler, dtype, greedy, *, prompt_tokens=None):
        self.sampler, self.dtype, self.greedy = sampler, dtype, greedy
        luck = SimpleNamespace(draft_call=lambda act, *words, **how: act(*words, **how))
        self.rows = [
            SimpleNamespace(draft=draft(), position=position, bonus=word, rng=luck)
            for position, word in zip(cache, bonus, strict=True)
        ]
        for index, row in enumerate(self.rows):
            if prompt_tokens is not None and row.position <= min(hidden.shape[1], prompt_tokens.shape[1]):
                tokens, known = (part[index : index + 1, -row.position :] for part in (prompt_tokens, hidden))
                row.draft.prefill_from_target_hidden(tokens, known, row.bonus, sampler, dtype, greedy)


@pytest.fixture
def engine(monkeypatch):
    reader = type("PromptProcessingBatch", (Reader,), {"prompt_step": Reader.prompt_step, "generate": Reader.generate})
    batch = type("MTPBatch", (Rounds,), {"__init__": Rounds.__init__})
    modules = {
        "mlx_vlm.speculative.mtp": SimpleNamespace(MTPBatch=batch, _mtp_draft_kwargs=lambda _draft, greedy, _sampler: {"greedy": greedy}),
        "mlx_vlm.generate.ar": SimpleNamespace(PromptProcessingBatch=reader),
        "mlx_vlm.speculative.utils": SimpleNamespace(SpeculativePrefill=Kept),
    }
    monkeypatch.setattr(engine_known_question.importlib, "import_module", modules.__getitem__)
    monkeypatch.setattr(engine_known_question, "mx", np)
    engine_known_question.install_in_mlx_vlm()
    return SimpleNamespace(reader=reader, batch=batch, modules=modules)


def _answer(engine, reader, positions, draft=Draft):
    while reader._input_ids.shape[1] > 1:
        reader.prompt_step()
    group = reader.generate(None)
    batch = engine.batch(None, draft, positions, group.hidden, [7] * len(positions), 4, None, int, True, prompt_tokens=group.prompt_tokens)
    return [row.draft for row in batch.rows], group


@pytest.mark.ac("MLX-305:AC1")
@pytest.mark.parametrize("position", [35, 90], ids=["whole", "its start was already known"])
def test_ac1_the_accelerator_reads_once_a_question_that_came_in_pieces(engine, position):
    [draft], _group = _answer(engine, engine.reader([range(35)]), [position])
    assert draft.read == [(list(range(35)), 7, True)]


@pytest.mark.ac("MLX-305:AC2")
@pytest.mark.parametrize("most", [12, 20, 34])
def test_ac2_only_the_end_of_the_question_is_kept(engine, monkeypatch, most):
    monkeypatch.setattr(engine_known_question, "_MOST_KNOWN", most)
    [draft], group = _answer(engine, engine.reader([range(35)]), [35])
    assert draft.read[0][0] == list(range(35 - most, 35)) and group.hidden.shape[1] == group.prompt_tokens.shape[1] == most


@pytest.mark.ac("MLX-305:AC3")
def test_ac3_each_question_is_read_alone(engine):
    """The shorter one is filled at its start, up to the length of the other."""
    questions = [[0] * 20 + list(range(100, 115)), list(range(35))]
    drafts, _group = _answer(engine, engine.reader(questions), [15, 35])
    assert [draft.read for draft in drafts] == [[(list(range(100, 115)), 7, True)], [(list(range(35)), 7, True)]]


@pytest.mark.ac("MLX-305:AC3")
@pytest.mark.parametrize("how", [
    {"padding": [5, 0]}, {"kind": "dflash"}, {"drafter": SimpleNamespace()},
], ids=["filled at the end", "another accelerator", "it does not read"])
def test_ac3_the_other_groups_are_read_as_before(engine, how):
    reader = engine.reader([range(35), range(35)], **how)
    while reader._input_ids.shape[1] > 1:
        reader.prompt_step()
    assert not any(reader.asked) and reader.generate(None).prompt_tokens.shape == (2, 1)


def test_an_accelerator_without_words_or_that_does_not_read_starts_as_before(engine):
    batch = engine.batch(None, SimpleNamespace, [35], _hidden(np.zeros((1, 9))), [7], 4, None, int, True, prompt_tokens=np.zeros((1, 9)))
    assert not vars(batch.rows[0].draft)
    assert engine.batch(None, Draft, [35], _hidden(np.zeros((1, 9))), [7], 4, None, int, True).rows[0].draft.read == []


def test_another_engine_guesses_as_before(monkeypatch, caplog):
    monkeypatch.setattr(engine_known_question.importlib, "import_module", lambda _name: SimpleNamespace())
    with caplog.at_level(logging.WARNING):
        engine_known_question.install_in_mlx_vlm()
    assert "without knowing the question" in caplog.text
