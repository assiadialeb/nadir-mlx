"""The quality tests grade the answer, not its presentation (MLX-184)."""

from __future__ import annotations

import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse

from orchestrator.benchmark_history import compare_context
from orchestrator.models import BenchmarkRun
from orchestrator.quality_benchmark_service import summarize_industry_metrics
from orchestrator.vendor.lm_eval_runner import normalize_lm_eval_results
from orchestrator.vendor.qualitybench import load_suite, score_response

pytestmark = pytest.mark.ticket("MLX-184")

SCORERS = {case["id"]: case["scorer"] for case in load_suite("text_platform")["cases"]}
RIGHT = {
    "json_person": '{"name": "Ada", "age": 30}',
    "json_array": '["alpha", "beta"]',
    "json_status": '{"status": "ok", "code": 200}',
    "json_empty_object": "{}",
}
# What lm-eval 0.4.13 gave for GLM-4.5-Air-5bit.
GSM8K = {"name": "gsm8k", "sample_len": 100, "exact_match,strict-match": 0.71, "exact_match,flexible-extract": 0.85}


@pytest.mark.ac("MLX-184:AC1")
@pytest.mark.parametrize("name", RIGHT)
@pytest.mark.parametrize("shape", ["{}", "```json\n{}\n```", "```\n{}\n```", "\n {} \n"])
def test_json_is_right_alone_or_in_a_code_block(name, shape) -> None:
    assert score_response(shape.replace("{}", RIGHT[name]), SCORERS[name])


@pytest.mark.ac("MLX-184:AC1")
@pytest.mark.parametrize(("name", "answer"), [
    ("json_array", '["beta", "alpha"]'), ("json_array", '["alpha", "beta", "gamma"]'), ("json_array", "alpha, beta"),
    ("json_array", '```json\n["alpha"]\n```'), ("json_empty_object", '{"a": 1}'), ("json_empty_object", "[]"),
    ("json_empty_object", "null"), ("json_empty_object", ""), ("json_empty_object", "```json\n{\n```"),
])
def test_wrong_json_is_still_refused(name, answer) -> None:
    assert not score_response(answer, SCORERS[name])


def _metrics(**tasks) -> dict:
    return summarize_industry_metrics(normalize_lm_eval_results({"results": tasks}))


@pytest.mark.ac("MLX-184:AC2")
def test_gsm8k_has_a_score_for_the_form_and_one_for_the_result() -> None:
    assert _metrics(gsm8k=GSM8K, ifeval={"prompt_level_strict_acc,none": 0.79}) == {
        "gsm8k_exact_match": 71.0, "gsm8k_result_match": 85.0, "ifeval_strict_acc": 79.0,
    }


@pytest.mark.ac("MLX-184:AC3")
def test_zero_is_a_score() -> None:
    assert _metrics(
        gsm8k={"exact_match,strict-match": 0.0, "exact_match,flexible-extract": 0.4},
        ifeval={"prompt_level_strict_acc,none": 0.0}, mmlu={"acc,none": 0.0},
    ) == {"gsm8k_exact_match": 0.0, "gsm8k_result_match": 40.0, "ifeval_strict_acc": 0.0, "mmlu_acc": 0.0}


@pytest.mark.django_db
@pytest.mark.ac("MLX-184:AC4")
def test_a_result_saved_before_still_opens_and_compares(client) -> None:
    client.force_login(get_user_model().objects.create_user("grader"))

    def make(**metrics) -> BenchmarkRun:
        return BenchmarkRun.objects.create(
            benchmark_kind="QUALITY", status="COMPLETED", target_type="ENDPOINT", model_id="GLM",
            endpoint_url="http://127.0.0.1:11380/v1", results={"metrics": metrics})

    before, after = make(gsm8k_exact_match=71.0), make(gsm8k_exact_match=71.0, gsm8k_result_match=85.0)
    pages = [client.get(reverse("benchmark_detail", args=[run.pk])).content.decode() for run in (before, after)]
    assert ["71%" in html for html in pages] == [True, True]
    assert ["GSM8K, result only" in html for html in pages] == [False, True]
    context = compare_context({"run_a": before.pk, "run_b": after.pk})
    assert [(row["label"], row["a"]["value"], row["b"]["value"]) for row in context["quality_rows"]] == [("GSM8K", "71%", "71%")]
    assert context["only"] == ["Only in B: quality (GSM8K, result only)."]
