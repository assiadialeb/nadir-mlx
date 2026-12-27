"""Compare only offers what can be compared (MLX-269)."""

from __future__ import annotations

import re

import pytest

from orchestrator.benchmark_history import compare_context
from orchestrator.tests.test_benchmark_history_pages import _speed, both, make, page
from orchestrator.tests.test_conversation_benchmark import Model, _stored

__all__ = ["both", "make", "page"]
pytestmark = [pytest.mark.ticket("MLX-269"), pytest.mark.django_db]

THINKER = {"categories": ["medium"], "concurrency": [1, 4], "num_requests": 20,
           "specialized": {"name": "thinker", "reasoning": "on"}}


def offered(**params) -> list[int]:
    return [pk for pk, _label in compare_context({key: run.pk for key, run in params.items()})["options_b"]]


@pytest.fixture
def talk(make):
    def run(name: str = "Chat-4B"):
        return make(name, results=_stored(Model(10)))
    return run


@pytest.mark.ac("MLX-269:AC1")
def test_ac1_the_second_menu_follows_the_first(make, both, talk) -> None:
    whole, chat = both(), talk()
    older_chat, long = talk("Other"), make("Other", _speed(scenario="long_conc1"))
    speed, other_whole = make("Other"), both("Other")
    assert offered(run_a=whole) == [other_whole.pk, speed.pk]  # The same kind first, though older or not.
    assert offered(run_a=speed) == [other_whole.pk, whole.pk]
    assert offered(run_a=chat) == [older_chat.pk]
    assert offered(run_a=long) == []
    assert len(offered()) == 6


@pytest.mark.ac("MLX-269:AC1")
def test_ac1_the_same_kind_comes_before_a_newer_result(make, both) -> None:
    first, second = make(), make("Other")
    newer = both("Other")
    assert offered(run_a=first) == [second.pk, newer.pk]


@pytest.mark.ac("MLX-269:AC1")
def test_ac1_nothing_to_compare_with(make, talk, page) -> None:
    make()
    assert "No other result has a test in common" in page("benchmark_compare", run_a=talk().pk)


@pytest.mark.ac("MLX-269:AC2")
def test_ac2_a_whole_part_is_named_in_one_word(make, both, page) -> None:
    whole, speed = both(), make("Other")
    context = compare_context({"run_a": whole.pk, "run_b": speed.pk})
    assert (len(context["speed_rows"]), context["quality_rows"], context["message_rows"]) == (1, [], [])
    assert context["only"] == ["Only in A: quality."]
    html = page("benchmark_compare", run_a=whole.pk, run_b=speed.pk)
    assert "Only in A: quality." in html
    assert 'id="quality-title"' not in html
    assert "This page shows the tests that both results have." not in page(
        "benchmark_compare", run_a=whole.pk, run_b=both("Other").pk)


@pytest.mark.ac("MLX-269:AC3")
def test_ac3_an_old_link_without_a_common_test(both, talk, page) -> None:
    whole, similar, chat = both(), both("Other"), talk()
    assert offered(run_a=whole, run_b=chat) == [similar.pk, chat.pk]
    html = page("benchmark_compare", run_a=whole.pk, run_b=chat.pk)
    assert "These two results have no test in common." in html
    assert "Only in A: speed, quality. Only in B: conversation." in html
    assert re.search(rf'href="\?run_a={whole.pk}&amp;run_b={similar.pk}"', html)
    assert 'id="speed-title"' not in html


@pytest.mark.ac("MLX-269:AC4")
def test_ac4_a_model_and_its_specialized_models_are_suggested(make) -> None:
    make()
    model = make()
    make(params=THINKER)
    special = make(params=THINKER)
    make("Other", params=THINKER)  # Its model was not tested.
    make(params=THINKER | {"concurrency": [1]})  # Another test.
    assert compare_context({})["pairs"] == [{"label": "Chat-4B and thinker: speed", "a": model.pk, "b": special.pk}]


@pytest.mark.ac("MLX-269:AC2")
def test_ac2_no_empty_bars_when_a_start_is_not_known(make, page) -> None:
    model, older = make(), make(params=THINKER)
    assert "Answer starts after" not in page("benchmark_compare", run_a=older.pk, run_b=model.pk)
    assert "Answer starts after" in page("benchmark_compare", run_a=model.pk, run_b=make("Other").pk)
