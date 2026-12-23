"""The Benchmarks pages: what is tested, and results that can be read (MLX-159)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse

from orchestrator import benchmark_results as results
from orchestrator import benchmark_service
from orchestrator.benchmark_service import execute_perf_benchmark
from orchestrator.models import BenchmarkRun, InferenceInstance
from orchestrator.vendor import llmbench

pytestmark = [pytest.mark.ticket("MLX-159"), pytest.mark.django_db]

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "static/orchestrator/css/nadir.min.css").read_text()
REFUSED = "Client error '401 Unauthorized' for url 'http://127.0.0.1:11380/v1'\nFor more information: ..."
ALL_FAILED = {"results": [{
    "scenario": "medium_conc4", "summary": {"error": "all requests failed", "failed_requests": 5, "wall_sec": 1},
    "requests": [{"error": REFUSED}],
}]}


def _summary(scenario: str = "medium_conc1", **values) -> dict:
    return {
        "scenario": scenario, "concurrency": 1, "success_rate": "20/20", "ttft_p50_ms": 107.4, "latency_p50_ms": 830,
        "latency_p95_ms": 1130, "tps_per_req_median": 40, "aggregate_tps": 61.04, **values,
    }


def _speed(*summaries: dict) -> dict:
    return {"results": [{"scenario": item["scenario"], "summary": item} for item in summaries]}


@pytest.fixture
def server() -> InferenceInstance:
    return InferenceInstance.objects.create(model_name="Chat-4B", port=11440, launch_mode="TEXT", status="RUNNING")


@pytest.fixture
def make(server):
    def run(kind: str = "PERF", status: str = "COMPLETED", **values) -> BenchmarkRun:
        params = {"host": "127.0.0.1", "port": 11380, "categories": ["medium"], "concurrency": [1, 4], "num_requests": 20}
        return BenchmarkRun.objects.create(**{
            "benchmark_kind": kind, "status": status, "target_type": "INSTANCE", "instance": server,
            "endpoint_url": "http://127.0.0.1:11380", "model_id": "chat", "params": params, **values,
        })
    return run


@pytest.fixture
def page(client):
    client.force_login(get_user_model().objects.create_user("bench-user", is_staff=True))

    def get(name: str, *args) -> str:
        response = client.get(reverse(name, args=args))
        assert response.status_code == 200
        return response.content.decode()
    return get


def _execute(run: BenchmarkRun, monkeypatch, tmp_path, answer: dict) -> dict:
    """Run the speed test with a fake program, and give the options it was started with."""
    output = tmp_path / "bench.json"
    output.write_text(json.dumps(answer))
    monkeypatch.setattr(benchmark_service, "_benchmark_output_path", lambda run_id: output)
    monkeypatch.setattr(benchmark_service, "gateway_api_key", lambda: "sample-key")
    with patch.object(benchmark_service.subprocess, "run", return_value=MagicMock(returncode=0)) as started:
        execute_perf_benchmark(run)
    run.refresh_from_db()
    return {"command": started.call_args.args[0], "env": started.call_args.kwargs["env"]}


# Running a test


def test_the_speed_test_has_the_key_of_the_gateway(make, monkeypatch, tmp_path) -> None:
    started = _execute(make(), monkeypatch, tmp_path, _speed(_summary()))
    assert "sample-key" not in " ".join(started["command"])
    with patch.dict(os.environ, started["env"], clear=True):
        assert llmbench._gateway_auth_headers() == {"Authorization": "Bearer sample-key"}


def test_another_program_does_not_get_the_key(make, monkeypatch, tmp_path, settings) -> None:
    settings.NADIR_BENCHMARK_ENDPOINT_ENABLED = True
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", "sample-key")
    run = make(target_type="ENDPOINT", instance=None, endpoint_url="http://localhost:11434")
    assert "sample-key" not in _execute(run, monkeypatch, tmp_path, _speed(_summary()))["env"].values()


def test_a_test_without_any_answer_failed_and_says_why(make, monkeypatch, tmp_path) -> None:
    run = make()
    _execute(run, monkeypatch, tmp_path, ALL_FAILED)
    assert (run.status, run.error_message) == ("FAILED", "No request was answered: the key was refused (401).")
    assert run.results == ALL_FAILED


def test_other_reasons_keep_their_first_line() -> None:
    entry = {"summary": {"error": "x"}, "requests": [{"error": "Connection refused\nmore"}]}
    assert results.no_answer_reason({"results": [entry]}) == "No request was answered. Connection refused"
    assert results.no_answer_reason({"results": [entry, {"summary": _summary()}]}) == ""
    assert results.no_answer_reason(None) == ""


def test_a_failed_scenario_keeps_its_name() -> None:
    summary = llmbench.BenchmarkResult("medium_conc4", 4, 5, "medium").summary()
    assert (summary["scenario"], summary["success_rate"], summary["error"]) == ("medium_conc4", "0/5", "all requests failed")


# The form


def test_the_form_offers_the_presets_and_starts_with_standard(page, server) -> None:
    html = page("benchmark")
    presets = re.findall(r'<input type="radio" name="preset".*?>', html, re.DOTALL)
    assert [re.search(r'value="(\w+)"', item)[1] for item in presets] == ["quick", "standard", "full"]
    assert ["checked" in item for item in presets] == [False, True, False]
    assert 'data-categories="short,medium,long" data-concurrency="1,2,4,8"' in presets[2]
    assert re.search(r'name="concurrency"[^>]*value="1,4"', html)
    assert re.search(r'name="num_requests"[^>]*value="20"', html)


def test_the_script_only_uses_fields_that_always_exist() -> None:
    """The presets stopped working when tests of other programs were disabled."""
    script = (ROOT / "static/orchestrator/js/benchmark.js").read_text()
    assert "endpoint_" not in script
    assert "getElementById('endpoint" not in script


def test_the_page_lists_results_and_compares_models(page, make) -> None:
    make(results=_speed(_summary()))
    parent = make("COMPLETE", results={"perf_summaries": [_summary(tps_per_req_median=52)]})
    make("PERF", parent_run=parent, results=_speed(_summary()))
    make(results=ALL_FAILED)
    make("QUALITY", "RUNNING")
    html = page("benchmark")
    rows = re.findall(r"<tr>.*?</tr>", html, re.DOTALL)[1:]
    assert ["Running" in rows[0], "Failed" in rows[1], "Speed and quality" in rows[2], "107 ms" in rows[3]] == [True] * 4
    assert len(rows) == 4
    assert "Follow" in rows[0] and "Delete…" not in rows[0]
    assert "52.0 tokens/s" in html
    assert "undefined" not in html


def test_the_page_without_result(page) -> None:
    html = page("benchmark")
    assert "No result yet" in html
    assert "No running model" in html


def test_models_are_sorted_by_their_last_speed(make) -> None:
    runs = [
        make(results=_speed(_summary(tps_per_req_median=20))),
        make(results=_speed(_summary(tps_per_req_median=99))),
        make(instance=None, model_id="other", results=_speed(_summary(tps_per_req_median=40))),
        make(instance=None, model_id="long only", results=_speed(_summary("long_conc1"))),
    ]
    speeds = results.speed_by_model(runs)
    assert [(row["label"], row["value"], row["width"]) for row in speeds] == [("other", "40.0", 100), ("Chat-4B", "20.0", 50)]


# One result


def test_a_result_shows_speed_and_quality_in_plain_words(page, make) -> None:
    run = make("COMPLETE", results={"perf_run_id": 0})
    make(parent_run=run, results=_speed(_summary(), _summary("medium_conc4", concurrency=4, aggregate_tps=122.08)))
    suite = {"cases": [{"id": "json_answer", "passed": True}, {"id": "tool_call", "passed": False}]}
    make("QUALITY", parent_run=run, results={
        "metrics": {"ifeval_strict_acc": 78, "text_platform_pass_rate": 50, "mmlu_acc": None},
        "platform": {"suites": {"text_platform": suite}}, "industry": {"skipped": True, "reason": "A package is missing."},
        "warnings": ["A package is missing."],
    })
    html = page("benchmark_detail", run.id)
    for text in ("Medium, one at a time", "Medium, four at once", "107 ms", "1.1 s", "122.1 tokens/s", "78%",
                 "Nadir-MLX tests", "Json answer", "Passed", "Every request was answered"):
        assert text in html
    assert html.count("A package is missing.") == 1
    assert "benchmark_live.js" not in html


def test_an_old_result_without_answer_explains_itself(page, make) -> None:
    html = page("benchmark_detail", make(results=ALL_FAILED).id)
    assert "the key was refused (401)" in html
    assert "undefined" not in html
    assert "Compare…" not in html


def test_a_running_test_shows_its_steps_and_updates(page, make) -> None:
    run = make("COMPLETE", "RUNNING")
    make("PERF", "RUNNING", parent_run=run)
    html = page("benchmark_detail", run.id)
    assert "1 of 2: speed" in html and "2 of 2: quality" in html
    assert "benchmark_live.js" in html and "Delete…" not in html
    assert "This test did not work" not in html


def test_the_words_of_a_result() -> None:
    assert results.scenario_label("long_conc16") == "Long, 16 at once"
    assert results.scenario_label(None) == "Test"
    [partial, failed] = results.speed_rows([
        _summary(success_rate="3/5", ttft_p50_ms="N/A"), {"scenario": "short_conc2", "error": "all requests failed"},
    ])
    assert (partial["success"], partial["starts"]) == ("3 of 5", "—")
    assert (failed["success"], failed["total"], failed["total_width"]) == ("None", "—", 0)
    assert results.speed_tiles([partial, failed])[3]["value"] == "Partial"
    assert results.speed_rows([{"scenario": "short_conc1"}])[0]["success"] == "—"
    assert results.preset_name({"categories": ["medium"], "concurrency": [1], "num_requests": 5}) == "Quick"
    assert results.preset_name({}) == "Custom"


# The same height everywhere


def test_fields_and_buttons_share_one_height() -> None:
    assert re.search(r":root\{--control:\d+px\}", CSS)
    for selector in (r"select:not\(\[multiple\]\)", r"\.btn", r"\.seg"):
        assert re.search(selector + r"\{[^}]*height:var\(--control\)", CSS)
    assert re.search(r"select:not\(\[multiple\]\)\{[^}]*appearance:none", CSS)
    own_height = re.compile(r'<(?:input|select|button)\b[^>]*class="[^"]*\b(?:py-|h-(?:7|8|9|10)\b)[^"]*"')
    templates = (ROOT / "templates").rglob("*.html")
    assert not [path.name for path in templates if own_height.search(path.read_text())]


@pytest.mark.ticket("MLX-180")
@pytest.mark.ac("MLX-180:AC5")
def test_the_page_says_that_the_questions_are_downloaded(client) -> None:
    client.force_login(get_user_model().objects.create_user("reader"))
    page = client.get(reverse("benchmark")).content.decode()
    assert "The first time, it downloads their questions" in page
