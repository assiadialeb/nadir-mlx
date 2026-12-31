"""MLX-289: a question is read in fewer pieces, so its answer starts sooner."""

import logging
import types

import pytest

from orchestrator import engine_prompts

pytestmark = pytest.mark.ticket("MLX-289")


@pytest.fixture
def engine(monkeypatch):
    """The part of mlx-vlm that cuts a question: `pieces` notes what each pass reads."""

    class PromptProcessingBatch:
        def __init__(self, length, stops=(), step=2048, right_pad=None):
            self._inputs_embeds = types.SimpleNamespace(shape=(1, length, 8))
            self.prefill_step_size, self._right_pad_per_row = step, right_pad
            self._processed_prompt_columns, self._stops, self.pieces = 0, stops, []

        def _next_apc_checkpoint_column(self):
            return next((stop for stop in self._stops if stop > self._processed_prompt_columns), None)

        def needs_processing(self):
            return self._next_apc_checkpoint_column() is not None or self._inputs_embeds.shape[1] > 1

        def prompt_step(self):
            left, stop = self._inputs_embeds.shape[1] - 1, self._next_apc_checkpoint_column()
            size = min(left if stop is None else stop - self._processed_prompt_columns, self.prefill_step_size or left)
            self._processed_prompt_columns += size
            self._inputs_embeds.shape = (1, left + 1 - size, 8)
            self.pieces.append(size)
            return size

        def read(self):
            while self.needs_processing():
                self.prompt_step()
            return [*self.pieces, self._inputs_embeds.shape[1]]

    class BatchGenerator:
        """The part that shares a piece between the new questions."""

        def __init__(self, writes, step=4096):
            self.prefill_step_size, self._generation_batch = step, [None] * writes

        def _prefill_chunk_size(self, batch_size, *, fallback=None):
            budget = self.prefill_step_size if self.prefill_step_size is not None else fallback
            if budget is None:
                return None
            return max(1, (min(budget, 256) if len(self._generation_batch) else budget) // batch_size)

    class APCCoordinator:
        def checkpoint_lengths(self, *lengths):
            return sorted(lengths)

    modules = {
        "mlx_vlm.generate.ar": types.SimpleNamespace(PromptProcessingBatch=PromptProcessingBatch, BatchGenerator=BatchGenerator),
        "mlx_vlm.apc_coordinator": types.SimpleNamespace(APCCoordinator=APCCoordinator),
    }
    monkeypatch.setattr(engine_prompts.importlib, "import_module", modules.__getitem__)
    return types.SimpleNamespace(batch=PromptProcessingBatch, coordinator=APCCoordinator, generator=BatchGenerator)


@pytest.mark.parametrize(
    ("length", "stops", "before", "after"),
    [
        (33, (), [32, 1], [32, 1]),
        (32, (), [31, 1], [32]),
        (500, (468,), [468, 31, 1], [468, 32]),
        (2400, (), [2048, 351, 1], [2399, 1]),
        (2400, (2368,), [2048, 320, 31, 1], [2368, 32]),
        (2400, (2048, 2368), [2048, 320, 31, 1], [2048, 320, 32]),
        (5000, (4968,), [2048, 2048, 872, 31, 1], [2048, 2048, 872, 32]),
    ],
)
def test_ac1_ac3_no_short_piece_is_read_alone(engine, length, stops, before, after):
    assert engine.batch(length, stops).read() == before

    engine_prompts.install_in_mlx_vlm()
    batch = engine.batch(length, stops)

    assert batch.read() == after and batch.prefill_step_size == 2048


def test_ac1_questions_of_several_lengths_end_as_before(engine):
    engine_prompts.install_in_mlx_vlm()

    assert engine.batch(20, right_pad=[0, 4]).read() == [19, 1]
    assert engine.batch(20, right_pad=[0, 0]).read() == [20]


def test_ac1_an_engine_without_steps_reads_all_at_once(engine):
    engine_prompts.install_in_mlx_vlm()

    assert engine.batch(500, (468,), step=None).read() == [468, 32]


def test_ac2_ac4_only_long_beginnings_are_kept(engine):
    engine_prompts.install_in_mlx_vlm()

    assert engine.coordinator().checkpoint_lengths(1, 18, 64, 2048, 2368) == [64, 2048, 2368]


@pytest.mark.parametrize("changed", ["signature", "gone"])
def test_ac5_another_mlx_vlm_is_left_as_it_is(engine, changed, caplog):
    if changed == "signature":
        engine.batch.prompt_step = lambda self, size: size
    else:
        del engine.batch._next_apc_checkpoint_column
    before = engine.batch.needs_processing, engine.batch.prompt_step, engine.coordinator.checkpoint_lengths

    with caplog.at_level(logging.WARNING):
        engine_prompts.install_in_mlx_vlm()

    assert (engine.batch.needs_processing, engine.batch.prompt_step, engine.coordinator.checkpoint_lengths) == before
    assert "ordinary speed" in caplog.text
