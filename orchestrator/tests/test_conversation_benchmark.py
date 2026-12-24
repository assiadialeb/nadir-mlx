"""A benchmark that measures a long conversation (MLX-192)."""

from __future__ import annotations

import json
import re
from unittest.mock import patch

import httpx
import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse

from orchestrator import benchmark_results as results
from orchestrator import benchmark_service as service
from orchestrator.benchmark_history import compare_context, history_context
from orchestrator.benchmark_selectors import build_comparison_snapshot
from orchestrator.conversation_benchmark import Reply, ask_server, measure_conversation, part_verdicts
from orchestrator.conversation_results import compared_messages, conversation_page
from orchestrator.mcp import measures
from orchestrator.models import BenchmarkRun, InferenceInstance

pytestmark = pytest.mark.ticket("MLX-192")
ac = pytest.mark.ac


class Model:
    """A model of 1,000 tokens/s, that keeps some conversations in memory."""

    def __init__(self, keeps: int = 10, says_it: bool = True, up_to: int = 10**9, fails: tuple[int, ...] = ()) -> None:
        self.keeps, self.says_it, self.up_to, self.fails = keeps, says_it, up_to, fails
        self.memory: list[str] = []
        self.asked: list[list[dict]] = []
        self.tools: list[object] = []

    def __call__(self, messages, tools) -> Reply:
        self.asked.append(list(messages))
        self.tools.append(tools)
        if len(self.asked) in self.fails:
            raise ValueError("out of memory")
        text = json.dumps(messages)[1:-1]
        read = max((len(old) for old in self.memory if text.startswith(old)), default=0) // 4
        cached = read if read <= self.up_to else 0
        self.memory = [*self.memory, text][-self.keeps:] if self.keeps else []
        prompt = len(text) // 4
        return Reply("Team 0.", prompt, cached if self.says_it else None, prompt - cached + 20.0, 50.0)


def _measure(model: Model, length: str = "quick", limit: int | None = None) -> dict:
    return measure_conversation(model, length, limit)


def _stored(model: Model, length: str = "quick") -> dict:
    measured = _measure(model, length)
    return {"warnings": measured.pop("warnings"), "conversation": measured}


# The conversation


@ac("MLX-192:AC1")
def test_the_conversation_grows_up_to_each_length() -> None:
    rows = _measure(Model(), "full")["messages"]
    texts = [row["prompt_tokens"] for row in rows if row["label"].startswith("Long text")]
    assert texts == pytest.approx([2000, 8000, 32000], rel=0.25)
    growing = [row for row in rows if row["part"] == "growing"]
    assert [row["known_tokens"] for row in growing[1:]] == [row["prompt_tokens"] for row in growing[:-1]]


@ac("MLX-192:AC1")
def test_the_limit_of_the_model_is_respected() -> None:
    measured = _measure(Model(), "full", limit=16384)
    # Above three quarters, the engine would summarize the start.
    assert 11000 < max(row["prompt_tokens"] for row in measured["messages"]) < 16384 * 3 / 4
    assert "Long text, up to 11,700 tokens" in [row["label"] for row in measured["messages"]]
    assert measured["warnings"] == ["This server accepts 16,384 tokens: longer conversations were not tried."]
    with pytest.raises(ValueError, match="too few for this test"):
        _measure(Model(), limit=2048)


@ac("MLX-192:AC1")
def test_each_test_starts_with_new_words() -> None:
    first, second = Model(), Model()
    _measure(first)
    _measure(second)
    starts = {model.asked[0][0]["content"][:30] for model in (first, second)}
    assert len(starts) == 2


@ac("MLX-192:AC3")
def test_two_conversations_take_turns_and_tools_are_used() -> None:
    model = Model()
    rows = _measure(model)["messages"]
    assert [(row["part"], row["conversation"]) for row in rows] == [
        *[("growing", "A")] * 4, ("turns", "B"), ("turns", "A"), ("turns", "B"), *[("tools", "C")] * 3,
    ]
    assert [bool(tools) for tools in model.tools] == [False] * 7 + [True] * 3
    call, answer = model.asked[8][-2:]
    assert call["tool_calls"][0]["id"] == answer["tool_call_id"]
    assert answer["role"] == "tool"


def test_a_reasoning_without_an_answer_does_not_break_the_conversation() -> None:
    asked = []

    def ask(messages, tools) -> Reply:
        asked.append(messages)
        return Reply("", 2000, None, 10, None)
    _measure(ask)
    assert {item["content"] for item in asked[3] if item["role"] == "assistant"} == {"Understood."}


# The verdict


@ac("MLX-192:AC4")
@pytest.mark.parametrize("says_it", [True, False])
@pytest.mark.parametrize(("keeps", "expected"), [
    (10, {"growing": "reused", "turns": "reused", "tools": "reused"}),
    (0, {"growing": "again", "turns": "again", "tools": "again"}),
    (1, {"growing": "reused", "turns": "again", "tools": "reused"}),
])
def test_the_verdict_with_or_without_the_help_of_the_server(says_it, keeps, expected) -> None:
    assert part_verdicts(_measure(Model(keeps, says_it))) == expected


@ac("MLX-192:AC4")
@pytest.mark.parametrize(("waits", "expected"), [
    # Measured with Gemma 4 E2B, with and without its memory. Its first message is slow.
    ([483, 299.8, 296.6, 294.2, 1691.2, 1604.9], {"growing": "again"}),
    ([121.3, 76.5, 289, 338, 1597.6, 171], {"growing": "reused"}),
    ([483, 299.8, 296.6, 294.2], {}),
])
def test_the_time_only_proves_something_when_reading_is_long(waits, expected) -> None:
    sizes = [2269, 2297, 8208, 8237, 32160, 32188]
    messages = [
        {"part": "growing", "prompt_tokens": size, "known_tokens": known, "cached_tokens": None, "starts_ms": wait}
        for size, known, wait in zip(sizes, [0, *sizes], waits, strict=False)
    ]
    assert part_verdicts({"messages": messages}) == expected


@ac("MLX-192:AC4")
def test_a_model_that_stops_reusing_when_it_gets_long() -> None:
    assert part_verdicts(_measure(Model(up_to=4000)))["growing"] == "partly"


@ac("MLX-192:AC4")
def test_saying_nothing_for_a_first_message_is_zero() -> None:
    measured = _measure(Model(keeps=0))
    for row in measured["messages"][:-1]:
        row["cached_tokens"] = None
    assert part_verdicts(measured)["growing"] == "again"
    assert part_verdicts({}) == {}


# When something fails


def test_a_failure_later_keeps_what_was_measured() -> None:
    measured = _measure(Model(fails=(3, 5)))
    assert measured["warnings"] == [
        "The long conversation stopped: out of memory",
        "Two conversations in turn were not fully measured: out of memory",
    ]
    assert part_verdicts(measured) == {"growing": "reused", "tools": "reused"}


def test_nothing_measured_is_an_error() -> None:
    with pytest.raises(ValueError, match="No request was answered: out of memory"):
        _measure(Model(fails=(1,)))


@pytest.mark.parametrize("sizes", [[2000, 2010, 5000], [2000, 1200, 7500]])
def test_a_server_that_shortens_the_conversation_is_told(sizes) -> None:
    sizes = iter([*sizes, *[8000] * 7])
    measured = _measure(lambda messages, tools: Reply("ok", next(sizes), None, 10, 1))
    assert "shortened the conversation by itself" in measured["warnings"][0]


# The request


def _ask(*lines: str, status: int = 200, error: Exception | None = None):
    sent = []

    def answer(request: httpx.Request) -> httpx.Response:
        if error:
            raise error
        sent.append(json.loads(request.content))
        return httpx.Response(status, text="\n\n".join(lines))
    client = httpx.Client(transport=httpx.MockTransport(answer))
    return ask_server(client, "http://127.0.0.1:1/v1/chat/completions", "chat"), sent


def _data(**chunk) -> str:
    return f"data: {json.dumps(chunk)}"


def _delta(**delta) -> str:
    return _data(choices=[{"delta": delta}])


@ac("MLX-192:AC2")
def test_the_answer_is_timed_and_counted() -> None:
    usage = {"prompt_tokens": 100, "completion_tokens": 9, "prompt_tokens_details": {"cached_tokens": 80}}
    ask, sent = _ask(
        ": waiting", _delta(role="assistant"), _delta(reasoning="Hm"), _delta(content="Team"), _delta(content=" 0."),
        _data(choices=[], usage=usage), "data: [DONE]",
    )
    reply = ask([{"role": "user", "content": "Hi"}], None)
    assert (reply.text, reply.prompt_tokens, reply.cached_tokens) == ("Team 0.", 100, 80)
    assert reply.starts_ms > 0
    assert reply.speed
    assert "tools" not in sent[0]
    # The settings of the server decide, like for a real app.
    assert "chat_template_kwargs" not in sent[0]


@pytest.mark.parametrize(("lines", "message"), [
    ([_data(error={"message": "too long"})], "too long"),
    ([_data(error="too long")], "too long"),
    ([_data(choices=[], usage={"prompt_tokens": 3})], "gave no answer"),
    ([_delta(content="Hi")], "does not say how many tokens"),
])
def test_an_answer_without_figures_says_why(lines, message) -> None:
    ask, _ = _ask(*lines)
    with pytest.raises(ValueError, match=message):
        ask([], [{"type": "function"}])


@pytest.mark.parametrize(("problem", "message"), [
    ({"status": 401}, "the key was refused"),
    ({"status": 500}, "the error 500"),
    ({"error": httpx.ReadTimeout("x")}, "no answer after 10 minutes"),
    ({"error": httpx.ConnectError("x")}, "connection with the server was lost"),
])
def test_a_refusal_is_told_in_plain_words(problem, message) -> None:
    ask, _ = _ask(**problem)
    with pytest.raises(ValueError, match=message):
        measure_conversation(ask, "quick")


# The run


@pytest.fixture
def server(db) -> InferenceInstance:
    return InferenceInstance.objects.create(model_name="Chat-4B", port=11440, launch_mode="TEXT", status="RUNNING")


@pytest.fixture
def make(server):
    def run(answers: dict | None = None, **values) -> BenchmarkRun:
        return BenchmarkRun.objects.create(**{
            "benchmark_kind": "PERF", "status": "COMPLETED", "target_type": "INSTANCE", "instance": server,
            "endpoint_url": "http://127.0.0.1:11380", "model_id": "chat", "results": answers,
            "params": {"host": "127.0.0.1", "port": 11380, "conversation": "quick"}, **values,
        })
    return run


def _run(run: BenchmarkRun, model) -> dict:
    with (
        patch.object(service, "ask_server", return_value=model) as asked,
        patch.object(service, "gateway_auth_headers", return_value={"Authorization": "Bearer sample-key"}),
    ):
        service._benchmark_thread(run.pk)
    run.refresh_from_db()
    return dict(asked.call_args.args[0].headers) if asked.called else {}


def test_a_run_keeps_the_messages(make) -> None:
    run = make(status="PENDING")
    assert _run(run, Model())["authorization"] == "Bearer sample-key"
    assert (run.status, len(run.results["conversation"]["messages"])) == ("COMPLETED", 10)


def test_another_program_does_not_get_the_key(make, settings) -> None:
    settings.NADIR_BENCHMARK_ENDPOINT_ENABLED = True
    run = make(status="PENDING", target_type="ENDPOINT", instance=None, params={
        "host": "localhost", "port": 11434, "conversation": "quick",
    })
    assert "authorization" not in _run(run, Model())
    assert run.status == "COMPLETED"


def test_a_failed_run_says_why(make) -> None:
    run = make(status="PENDING")
    _run(run, Model(fails=(1,)))
    assert (run.status, run.error_message) == ("FAILED", "No request was answered: out of memory")


@ac("MLX-192:AC5")
def test_the_form_asks_for_a_conversation(server) -> None:
    form = service.parse_benchmark_form({"benchmark_kind": "CONVERSATION", "instance_id": "1", "conversation": "full"})
    assert (form["benchmark_kind"], form["params"]) == ("PERF", {"conversation": "full"})
    with pytest.raises(ValueError, match="quick or full"):
        service.parse_benchmark_form({"benchmark_kind": "CONVERSATION", "conversation": "endless"})


# The pages


@pytest.fixture
def page(client, db):
    client.force_login(get_user_model().objects.create_user("bench-user", is_staff=True))

    def get(name: str, *args, **query) -> str:
        response = client.get(reverse(name, args=args), query)
        assert response.status_code == 200
        return re.sub(r"\s+", " ", response.content.decode())
    return get


@ac("MLX-192:AC5")
def test_the_form_offers_both_lengths(page) -> None:
    shown = page("benchmark")
    assert 'name="benchmark_kind" value="CONVERSATION"' in shown
    assert re.search(r'name="conversation" value="quick"[^>]*checked', shown)
    assert "About 1 minute." in shown


@ac("MLX-192:AC2")
@pytest.mark.parametrize(("keeps", "title"), [
    (10, "This model reuses the conversation"), (0, "This model reads everything again"),
])
def test_the_page_answers_first_then_shows_each_message(make, page, keeps, title) -> None:
    shown = page("benchmark_detail", make(_stored(Model(keeps))).pk)
    assert title in shown
    assert shown.count("Two conversations in turn") == 2
    for label in ("Long text, up to 8,000 tokens", "Back to the first one", "Long result of a tool", "Already read"):
        assert label in shown
    assert "50.0" in shown


def test_the_page_of_a_run_in_progress_or_of_another_test(make, page) -> None:
    assert conversation_page(None) is None
    assert "Conversation ·" in page("benchmark_detail", make(status="RUNNING").pk)


def test_a_server_that_says_nothing_shows_a_dash(make) -> None:
    rows = conversation_page(_stored(Model(says_it=False)))["rows"]
    assert {row["already_read"] for row in rows} == {"—"}


def test_a_part_that_failed_is_not_measured() -> None:
    parts = conversation_page(_stored(Model(fails=(5,))))["parts"]
    assert [part["label"] for part in parts] == ["Reused", "Not measured", "Reused"]


def test_the_history_tells_it_apart_from_a_speed_test(make) -> None:
    run = make(_stored(Model(0)))
    row = results.run_row(run)
    assert (row["kind"], row["preset"], row["score"]) == ("Conversation", "Quick", "Read again")
    assert results.speed_by_model([run]) == []
    assert ("conversation:quick", "Conversation: Quick") in history_context({})["choices"]["presets"]


@ac("MLX-192:AC2")
def test_two_models_are_compared_message_by_message(make, page) -> None:
    runs = [make(_stored(Model(keeps))) for keeps in (10, 0)]
    context = compare_context({"run_a": runs[0].pk, "run_b": runs[1].pk})
    assert len(context["message_rows"]) == 10
    question = next(row for row in context["message_rows"] if "after 8,000" in row["label"])
    assert question["a"]["starts_width"] < 10 < question["b"]["starts_width"]
    assert "Growing conversation: short question" in page("benchmark_compare", run_a=runs[0].pk, run_b=runs[1].pk)
    assert build_comparison_snapshot(*runs)["runs"]["left"]["conversation"]["length"] == "quick"
    assert compared_messages(None, None) == []


# The assistant


def test_an_assistant_can_run_and_read_it(server, make) -> None:
    with patch.object(service, "_start_benchmark_thread"):
        started = measures.start_run(server.pk, "CONVERSATION", "full")
    run = BenchmarkRun.objects.get(pk=started["run_id"])
    assert (started["kind"], run.benchmark_kind, run.params["conversation"]) == ("CONVERSATION", "PERF", "full")
    assert "options" in run.params
    done = make(_stored(Model()))
    assert measures.get_run(done.pk)["conversation"]["verdicts"]["growing"] == "reused"
    assert measures.compare_runs(done.pk, done.pk)["conversation"]["second"]["messages"]


def test_an_assistant_cannot_ask_for_an_unknown_length(server) -> None:
    with pytest.raises(ValueError, match="quick, full"):
        measures.start_run(server.pk, "CONVERSATION", "standard")
