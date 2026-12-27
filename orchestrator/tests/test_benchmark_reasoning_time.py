"""The speed test of a model that reasons: the real wait before its answer (MLX-268)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from django.urls import reverse

from orchestrator import benchmark_results as results
from orchestrator import benchmark_selectors as selectors
from orchestrator.benchmark_history import compare_context, history_context
from orchestrator.mcp import measures
from orchestrator.tests.test_benchmark_specialized import finished, no_thread, server, user
from orchestrator.vendor import llmbench

__all__ = ["no_thread", "server", "user"]
pytestmark = [pytest.mark.ticket("MLX-268"), pytest.mark.django_db]

SUMMARY = {
    "scenario": "medium_conc1", "concurrency": 1, "success_rate": "5/5", "ttft_p50_ms": 2600, "latency_p50_ms": 6400,
    "latency_p95_ms": 7700, "tps_per_req_median": 40, "aggregate_tps": 45,
}
NEW = {"results": [{"summary": SUMMARY | {"reasoning_tokens_median": 1064}}]}
OLD = {"results": [{"summary": SUMMARY | {"ttft_p50_ms": 165}}]}


def ask(monkeypatch, pieces: list[tuple[str, str]], *, keep: bool = True, usage: int | None = None, limit: int = 3):
    """One request to a server that streams these pieces. Returns the result, the request, and the clock."""
    sent, clock = [], [0.0]
    monkeypatch.setattr(llmbench.time, "perf_counter", lambda: clock[0])

    async def stream():
        for name, text in pieces:
            clock[0] += 1
            yield f"data: {json.dumps({'choices': [{'delta': {name: text}}]})}\n\n".encode()
        if usage:
            yield f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': 9, 'completion_tokens': usage}})}\n\n".encode()
        yield b"data: [DONE]\n\n"

    def reply(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, content=stream())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            return await llmbench.single_request(client, "http://model", "m", "Hi", limit, 0.0, True, keep)

    return asyncio.run(run()), sent[0], clock[0]


THOUGHT = [("reasoning_content", "Let"), ("reasoning_content", " me"), ("reasoning", " think")]


@pytest.mark.ac("MLX-268:AC1")
def test_ac1_the_answer_starts_after_the_reasoning(monkeypatch) -> None:
    result, _sent, _clock = ask(monkeypatch, [*THOUGHT, ("content", "Four")], usage=5)
    assert (result.ttft_ms, result.reasoning_tokens, result.completion_tokens) == (4000, 3, 5)


@pytest.mark.ac("MLX-268:AC1")
def test_ac1_without_reasoning_nothing_changes(monkeypatch) -> None:
    result, sent, _clock = ask(monkeypatch, [("content", "a")] * 4, keep=False, usage=4)
    assert (result.success, result.ttft_ms, result.total_ms, result.reasoning_tokens) == (True, 1000, 4000, None)
    assert sent["max_tokens"] == 3
    summary = llmbench.BenchmarkResult("short_conc1", 1, 1, "short", [result]).summary()
    assert "reasoning_tokens_median" not in summary


@pytest.mark.ac("MLX-268:AC2")
def test_ac2_the_answer_has_the_length_of_the_test(monkeypatch) -> None:
    result, sent, clock = ask(monkeypatch, [*THOUGHT * 4, *[("content", "a")] * 50], limit=3)
    assert sent["max_tokens"] == llmbench.REASONING_ROOM + 3
    assert clock == 15  # Twelve pieces of reasoning, three of answer, and nothing more is read.
    assert (result.success, result.completion_tokens, result.total_ms) == (True, 15, 15000)


@pytest.mark.ac("MLX-268:AC4")
def test_ac4_a_reasoning_without_an_answer_is_a_failure(monkeypatch) -> None:
    result, _sent, _clock = ask(monkeypatch, THOUGHT, usage=3)
    assert not result.success
    entry = {"summary": llmbench.BenchmarkResult("short_conc1", 1, 1, "short", [result]).summary(),
             "requests": [{"error": result.error}]}
    assert results.no_answer_reason({"results": [entry]}) == (
        "No request was answered. The model gave no answer after 3 tokens of reasoning.")


@pytest.mark.ac("MLX-268:AC3")
def test_ac3_the_page_shows_the_reasoning(user, server) -> None:
    html = user.get(reverse("benchmark_detail", args=[finished(server, "thinker", results=NEW).pk])).content.decode()
    assert "1,064 tokens" in html
    assert "2.6 s" in html
    assert "The tokens/s count the reasoning." in html
    other = user.get(reverse("benchmark_detail", args=[finished(server, results=OLD).pk])).content.decode()
    assert "<th>Reasoning</th>" not in other
    assert "165 ms" in other


@pytest.mark.ac("MLX-268:AC5")
@pytest.mark.parametrize("kind", ["PERF", "COMPLETE"])
def test_ac5_an_older_result_shows_no_wrong_time(user, server, kind) -> None:
    stored = OLD if kind == "PERF" else {"perf_summaries": [OLD["results"][0]["summary"]]}
    run = finished(server, "thinker", results=stored, benchmark_kind=kind)
    [summary] = selectors.resolve_perf_summaries(run)
    assert (summary["ttft_p50_ms"], summary["latency_p50_ms"], summary["aggregate_tps"]) == (None, None, 45)
    html = user.get(reverse("benchmark_detail", args=[run.pk])).content.decode()
    assert "Run it again" in html
    assert "165 ms" not in html
    assert history_context({"model": "thinker"})["rows"][0]["starts"] == "—"
    assert measures.get_run(run.pk)["speed"][0]["ttft_p50_ms"] is None


@pytest.mark.ac("MLX-268:AC6")
def test_ac6_compare_says_which_one_reasons(user, server) -> None:
    base, new, old = finished(server, results=OLD), finished(server, "thinker", results=NEW), finished(
        server, "thinker", results=OLD)

    def warning(run_a, run_b) -> str:
        return compare_context({"run_a": run_a.pk, "run_b": run_b.pk})["speed_warning"]

    assert warning(new, base).startswith("Only A reasons")
    assert warning(base, new).startswith("Only B reasons")
    assert warning(base, old).startswith("B: this older test")
    assert warning(base, base) == warning(new, new) == ""
    html = user.get(reverse("benchmark_compare"), {"run_a": new.pk, "run_b": base.pk}).content.decode()
    assert "A whole answer" in html
    assert "6.4 s" in html
