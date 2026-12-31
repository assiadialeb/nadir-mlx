"""MLX-310: questions that come while an answer is written are read in larger pieces."""

import logging

import pytest

from orchestrator import engine_prompts
from orchestrator.tests.test_engine_prompts_mlx289 import engine  # noqa: F401  (the same small mlx-vlm)

pytestmark = pytest.mark.ticket("MLX-310")


def _size(engine, questions, *, writes=1, step=4096, **options):  # noqa: F811
    return engine.generator(writes, step)._prefill_chunk_size(questions, **options)


@pytest.mark.ac("MLX-310:AC1")
@pytest.mark.parametrize(("questions", "before", "after"), [(1, 256, 1024), (7, 36, 146), (2000, 1, 1)])
def test_ac1_new_questions_are_read_in_larger_pieces(engine, questions, before, after):  # noqa: F811
    assert _size(engine, questions) == before

    engine_prompts.install_in_mlx_vlm("qwen4_exp")

    assert _size(engine, questions) == after


@pytest.mark.ac("MLX-310:AC2")
def test_ac2_nothing_changes_when_no_answer_is_written(engine):  # noqa: F811
    engine_prompts.install_in_mlx_vlm("qwen4_exp")

    assert _size(engine, 1, writes=0) == 4096
    assert _size(engine, 1, writes=0, step=None) is None


@pytest.mark.ac("MLX-310:AC2")
@pytest.mark.parametrize(("step", "options"), [(512, {}), (None, {"fallback": 512})])
def test_ac2_a_smaller_piece_asked_by_the_user_is_kept(engine, step, options):  # noqa: F811
    engine_prompts.install_in_mlx_vlm("qwen4_exp")

    assert _size(engine, 1, step=step, **options) == 512


@pytest.mark.ac("MLX-310:AC3")
@pytest.mark.parametrize("model_type", ["gemma4", None])
def test_ac3_a_model_that_reads_more_slowly_is_left_as_it_is(engine, model_type):  # noqa: F811
    engine_prompts.install_in_mlx_vlm(model_type)

    assert _size(engine, 1) == 256


@pytest.mark.ac("MLX-310:AC4")
def test_ac4_another_mlx_vlm_is_left_as_it_is(engine, caplog):  # noqa: F811
    engine.generator._prefill_chunk_size = lambda self, rows: 7

    with caplog.at_level(logging.WARNING):
        engine_prompts.install_in_mlx_vlm("qwen4_exp")

    assert engine.generator(1)._prefill_chunk_size(1) == 7 and "ordinary speed" in caplog.text
