"""The History and Compare pages of the benchmarks (MLX-159)."""

from __future__ import annotations

import re
from datetime import timedelta

import pytest
from django.contrib.auth import get_user_model
from django.http import Http404
from django.urls import reverse
from django.utils import timezone

from orchestrator.benchmark_history import compare_context, history_context
from orchestrator.models import BenchmarkRun, InferenceInstance

pytestmark = [pytest.mark.ticket("MLX-159"), pytest.mark.django_db]

SCORES = {"ifeval_strict_acc": 82.5, "gsm8k_exact_match": 71}


def _speed(starts: float = 100, total: float = 50, scenario: str = "medium_conc1") -> dict:
    return {
        "scenario": scenario, "concurrency": 1, "success_rate": "20/20", "ttft_p50_ms": starts,
        "latency_p50_ms": 800, "latency_p95_ms": 1200, "tps_per_req_median": total, "aggregate_tps": total,
    }


@pytest.fixture
def make():
    age = iter(range(100, 0, -1))

    def run(name: str = "Chat-4B", *speeds: dict, **values) -> BenchmarkRun:
        server, _ = InferenceInstance.objects.get_or_create(
            model_name=name, defaults={"port": 11440 + InferenceInstance.objects.count(), "launch_mode": "TEXT"},
        )
        return BenchmarkRun.objects.create(**{
            "benchmark_kind": "PERF", "status": "COMPLETED", "target_type": "INSTANCE", "instance": server,
            "endpoint_url": "http://127.0.0.1:11380/v1", "completed_at": timezone.now() - timedelta(hours=next(age)),
            "params": {"categories": ["medium"], "concurrency": [1, 4], "num_requests": 20},
            "results": {"results": [{"summary": speed} for speed in speeds or [_speed()]]}, **values,
        })
    return run


@pytest.fixture
def both(make):
    """A test of speed and quality, with its two halves."""
    def run(name: str = "Chat-4B", total: float = 50, **scores) -> BenchmarkRun:
        parent = make(name, benchmark_kind="COMPLETE", results={
            "perf_summaries": [_speed(total=total)], "quality_summary": scores or SCORES,
        })
        make(name, _speed(total=total), parent_run=parent)
        make(name, benchmark_kind="QUALITY", parent_run=parent, results={"metrics": scores or SCORES})
        return parent
    return run


@pytest.fixture
def page(client):
    client.force_login(get_user_model().objects.create_user("history-user"))

    def get(name: str, **params) -> str:
        response = client.get(reverse(name), params)
        assert response.status_code == 200
        return response.content.decode()
    return get


# History


def test_the_history_shows_plain_words_and_keeps_every_filter(page, make, both) -> None:
    make(params={"categories": ["short"], "concurrency": [2], "num_requests": 7})
    both()
    html = page("benchmark_history")
    assert set(re.findall(r'<select name="(\w+)"', html)) == {
        "model", "benchmark_kind", "status", "preset", "target_type", "launch_mode", "instance_id", "scenario",
    }
    for words in ("Speed and quality", "IFEval 82.5%", "Standard", "Custom: short; 2 at the same time", "2 results"):
        assert words in html
    assert "medium_conc1</option>" not in html
    assert "<details class=\"card\">" in html


def test_a_used_filter_is_visible(page, make) -> None:
    make()
    html = page("benchmark_history", target_type="ENDPOINT")
    assert '<details class="card" open>' in html
    assert "No result with these choices." in html
    assert "Show All" in html


def test_an_empty_history_says_what_to_do(page) -> None:
    assert "Run a first test" in page("benchmark_history")


def test_pages_keep_the_choices(page, make) -> None:
    for _ in range(26):
        make()
    html = page("benchmark_history", model="Chat-4B")
    assert "Page 1 of 2" in html
    assert re.search(r'href="\?model=Chat-4B&amp;[^"]*page=2"|href="\?model=Chat-4B&[^"]*page=2"', html)


def test_the_charts_follow_one_model(make, both) -> None:
    make("Chat-4B", _speed(120, 40))
    both("Chat-4B", 60)
    make("Chat-4B-long", _speed(90, 90))
    assert history_context({})["trends"] == []
    assert history_context({})["choose_a_model"]

    # "Chat-4B" is also found in the longer name: only the exact one counts.
    context = history_context({"model": "Chat-4B"})
    speed = next(trend for trend in context["trends"] if trend["id"] == "aggregate_tps")
    assert (speed["values"], speed["first"], speed["last"]) == ([40, 60], "40.0", "60.0")
    assert len(context["trends"]) == 4


def test_the_charts_do_not_mix_tests_or_programs(make) -> None:
    make("Chat-4B", _speed(120, 40))
    make("Chat-4B", _speed(120, 200, "medium_conc4"))
    make("Chat-4B", _speed(120, 10), target_type="ENDPOINT", instance=None, model_id="Chat-4B")
    assert history_context({"model": "Chat-4B"})["trends"] == []  # One point is not a trend.


# Compare


def test_two_results_have_the_same_scale(make, page) -> None:
    run_a = make("Chat-4B", _speed(100, 50), _speed(150, 100, "medium_conc4"))
    run_b = make("Other", _speed(200, 25), _speed(300, 40, "long_conc1"))
    context = compare_context({"run_a": run_a.pk, "run_b": run_b.pk})
    rows = context["speed_rows"]
    # The scale is that of the shared test: the longest bar would be the one of a line that is not shown.
    assert [row["label"] for row in rows] == ["Medium, one at a time"]
    assert (rows[0]["a"]["total_width"], rows[0]["b"]["total_width"]) == (100, 50)
    assert context["only"] == ["Only in A: speed (Medium, four at once).", "Only in B: speed (Long, one at a time)."]
    assert "Only in A: speed (Medium, four at once)." in page("benchmark_compare", run_a=run_a.pk, run_b=run_b.pk)


def test_quality_is_compared_too(both, make) -> None:
    run_a, run_b = both(), both("Other", ifeval_strict_acc=60)
    context = compare_context({"run_a": run_a.pk, "run_b": run_b.pk})
    assert [(row["label"], row["a"]["value"], row["b"]["value"]) for row in context["quality_rows"]] == [
        ("IFEval", "82.5%", "60%"),
    ]
    assert context["only"] == ["Only in A: quality (GSM8K)."]
    assert context["speed_rows"][0]["a"]["total"] == "50.0"


def test_an_older_link_to_one_half_shows_the_whole_test(both) -> None:
    parent = both()
    half = parent.child_runs.first()
    context = compare_context({"run_a": half.pk})
    assert context["run_a"] == parent
    assert [pk for pk, _label in context["options"]] == [parent.pk]
    assert "speed_rows" not in context


def test_an_unknown_result_is_not_found() -> None:
    with pytest.raises(Http404):
        compare_context({"run_a": "999"})


def test_the_same_pair_is_suggested_once_with_nadir_first(make) -> None:
    ours = make()
    theirs = [
        make(target_type="ENDPOINT", instance=None, model_id="Chat-4B", endpoint_url="http://localhost:11434/v1")
        for _ in range(2)
    ]
    ours_again = make()
    pairs = compare_context({})["pairs"]
    assert [pair["label"] for pair in pairs] == ["Chat-4B: Nadir-MLX and localhost:11434"]
    assert pairs[0]["a"] in (ours.pk, ours_again.pk)
    assert pairs[0]["b"] in [run.pk for run in theirs]


def test_fast_drafting_is_suggested(make) -> None:
    make()
    make(params={"categories": ["medium"], "concurrency": [1, 4], "num_requests": 20, "draft_profile": {"draft_kind": "mtp"}})
    labels = [pair["label"] for pair in compare_context({})["pairs"]]
    assert labels == ["Chat-4B: with fast drafting (MTP) and without fast drafting"]


def test_the_compare_page_says_what_is_missing(page, make) -> None:
    assert "Two completed tests are needed." in page("benchmark_compare")
    make()
    make()
    assert "Choose two results." in page("benchmark_compare")


def test_the_export_of_a_speed_and_quality_test_has_its_figures(client, both, page) -> None:
    run_a, run_b = both(), both("Other")
    answer = client.get(reverse("benchmark_compare_export"), {"run_a": run_a.pk, "run_b": run_b.pk}).json()
    assert answer["scenario_alignment"][0]["left"]["aggregate_tps"] == 50
