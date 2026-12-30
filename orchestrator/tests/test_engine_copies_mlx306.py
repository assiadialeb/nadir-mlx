"""MLX-306: a passage that is written again is proposed at once, and the model checks it."""

import logging
import random
from types import SimpleNamespace

import numpy as np
import pytest

from orchestrator import engine_copies, engine_mtp

pytestmark = pytest.mark.ticket("MLX-306")
PASSAGE = list(range(100, 300))
SAME = engine_copies._SAME


def _draft(kind="mtp_base", **state):
    def draft_block(self, *_given, **_options):
        self.guessed += 1
        return np.array([[-1]])

    draft_block.__module__ = f"mlx_vlm.speculative.drafters.{kind}"
    draft = type("Draft", (), {"draft_block": draft_block})()
    vars(draft).update({"guessed": 0} | state)
    return draft


class Batch:
    """``MTPBatch``: the model wants the words of ``answer``. ``checked`` lists how many it checked at each step."""

    def __init__(self, text, answer, *, kind="mtp_base", requests=1, asked=None, greedy=True, **state):
        self.rows = [SimpleNamespace(draft=_draft(kind, **state), bonus=answer[0]) for _ in range(requests)]
        self.draft, self.dtype, self.greedy, self.positioned = self.rows[0].draft, int, greedy, False
        self.block_size, self.configured_block_size, self.requested_block_size = 4, 4, asked
        self.answer, self.at, self.checked = answer, 1, []
        for row in self.rows:
            row.copies = engine_copies.Copies([*text, row.bonus])

    def step(self, budgets, positions, thinking_budget_criteria=None):
        words = self.rows[0].draft.draft_block(self.block_size).tolist()[0]
        right = 0
        while right < len(words) and words[right] == self.answer[self.at + right]:
            right += 1
        self.checked.append(len(words))
        new = self.answer[self.at : self.at + right + 1]
        self.at += len(new)
        return [new for _ in self.rows]


@pytest.fixture
def write(monkeypatch):
    monkeypatch.setattr(engine_copies, "mx", np)

    def _write(text, answer, steps=1, budget=10_000, **options):
        kind = type("MTPBatch", (Batch,), {"step": Batch.step})
        engine_copies._copy_when_possible(kind)
        batch = kind(text, answer, **options)
        for _ in range(steps):
            batch.step([budget], [0])
        return batch

    return _write


@pytest.mark.ac("MLX-306:AC1")
def test_ac1_the_words_that_followed_are_proposed_at_once(write):
    batch = write(PASSAGE, [*PASSAGE[:SAME], *PASSAGE[SAME:], 7, 8], steps=SAME)
    assert batch.checked == [1] * (SAME - 1) + [engine_copies._WIDTHS[0]]
    assert batch.draft.guessed == SAME - 1 and "draft_block" not in vars(batch.draft)


@pytest.mark.ac("MLX-306:AC1")
def test_ac1_the_last_time_counts_and_words_of_the_answer_too():
    copies = engine_copies.Copies([*PASSAGE[:20], 1, 2, 3])
    copies.add([*PASSAGE[:SAME], 5, 6])
    assert copies.next_words() == []
    copies.add(PASSAGE[:SAME])
    assert copies.next_words()[:3] == [5, 6, PASSAGE[0]]


@pytest.mark.ac("MLX-306:AC1")
def test_ac1_what_the_accelerator_guessed_ahead_is_forgotten(write):
    batch = write(PASSAGE + PASSAGE[:SAME - 1], PASSAGE[SAME - 1 :], _seed_token=4, _seed_hidden=5, _round_appended=2)
    assert (batch.draft._seed_token, batch.draft._seed_hidden, batch.draft._round_appended) == (None, None, 0)


@pytest.mark.ac("MLX-306:AC1")
def test_ac1_a_resting_accelerator_comes_back_first(write, monkeypatch):
    asked = []
    monkeypatch.setattr(engine_mtp, "is_resting", lambda _batch: True)
    monkeypatch.setattr(engine_mtp, "rest", lambda _batch, *_given, is_last: asked.append(is_last) or [[PASSAGE[SAME]]])
    assert write(PASSAGE + PASSAGE[: SAME - 1], PASSAGE[SAME - 1 :]).checked == [] and asked == [True]


@pytest.mark.ac("MLX-306:AC2")
def test_ac2_a_right_copy_grows_and_a_wrong_one_stops(write):
    batch = write(PASSAGE + PASSAGE[: SAME - 1], [*PASSAGE[SAME - 1 : 150], *[9] * 40], steps=6)
    assert batch.checked[:5] == [7, 15, 47, 47, 47]
    copies = engine_copies.Copies(PASSAGE + PASSAGE[:SAME])
    copies.learn(7, 0)
    assert [bool(copies.next_words()) for _ in range(engine_copies._PAUSE + 1)] == [False] * engine_copies._PAUSE + [True]


@pytest.mark.ac("MLX-306:AC2")
def test_ac2_a_copy_stops_at_the_end_of_the_answer(write):
    assert write(PASSAGE + PASSAGE[: SAME - 1], PASSAGE[SAME - 1 :], budget=4).checked == [3]


@pytest.mark.ac("MLX-306:AC3")
@pytest.mark.parametrize("how", [
    {"requests": 2}, {"kind": "nemotron_h_mtp"}, {"asked": 3}, {"greedy": False},
], ids=["two requests", "another accelerator", "a chosen number of guesses", "draws in order"])
def test_ac3_the_others_guess_as_before(write, how):
    batch = write(PASSAGE + PASSAGE[: SAME - 1], PASSAGE[SAME - 1 :], **how)
    assert batch.checked == [1] and batch.draft.guessed == 1


@pytest.mark.ac("MLX-306:AC4")
def test_ac4_the_answer_does_not_change(write):
    luck = random.Random(3)
    text = [luck.randrange(6) for _ in range(3000)]
    answer = [*text[500:700], *(luck.randrange(6) for _ in range(300)), *text[900:1100], *[0] * 60]
    batch = write(text, answer, steps=150)
    assert batch.at > 150 and batch.rows[0].copies._text == [*text, *answer[: batch.at]]


@pytest.fixture
def engine(monkeypatch):
    """The part of mlx-vlm that reads the questions, then starts the answers."""
    class Reader:
        draft_kind = "mtp"

        def __init__(self, *meta):
            self._apc_meta = list(meta)

        def generate(self):
            return Writer()

    class Writer:
        def __init__(self):
            self.prompt_tokens, self._batch_state = np.array([[5, 6]]), None

        def _ensure_batch_state(self):
            self._batch_state = self._batch_state or batch()

    class batch:
        def __init__(self):
            self.rows = [SimpleNamespace(bonus=9)]

        def step(self, budgets, positions, thinking_budget_criteria=None):
            return [[4]]

    monkeypatch.setattr(engine_mtp, "batch_of_mlx_vlm", lambda: batch)
    module = SimpleNamespace(PromptProcessingBatch=Reader, SpeculativeGenerationBatch=Writer)
    monkeypatch.setattr(engine_copies.importlib, "import_module", lambda _name: module)
    engine_copies.install_in_mlx_vlm()
    return module


@pytest.mark.ac("MLX-306:AC1")
@pytest.mark.parametrize(("meta", "text"), [([{"full_input_ids": [1, 2, 3]}], [1, 2, 3, 9]), ([None], [5, 6, 9]), ([], [5, 6, 9])])
def test_ac1_the_whole_talk_can_be_copied(engine, meta, text):
    """With the part that was in memory and is not read again."""
    group = engine.PromptProcessingBatch(*meta).generate()
    group._ensure_batch_state()
    row = group._batch_state.rows[0]
    group._ensure_batch_state()
    assert row.copies._text == text and "texts" not in vars(group)


@pytest.mark.ac("MLX-306:AC3")
def test_ac3_another_kind_of_accelerator_gets_no_text(engine, monkeypatch):
    monkeypatch.setattr(engine.PromptProcessingBatch, "draft_kind", None)
    assert "texts" not in vars(engine.PromptProcessingBatch({"full_input_ids": [1]}).generate())


def test_another_engine_guesses_as_before(monkeypatch, caplog):
    monkeypatch.setattr(engine_copies.importlib, "import_module", lambda _name: SimpleNamespace())
    with caplog.at_level(logging.WARNING):
        engine_copies.install_in_mlx_vlm()
    assert "word by word" in caplog.text
