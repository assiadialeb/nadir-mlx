"""Each request that reached a model gives one line of numbers, whatever the API (MLX-206)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from orchestrator import people, usage
from orchestrator.gateway_client_auth import UNCOUNTED
from orchestrator.gateway_telemetry_services import flush_gateway_timing_writes
from orchestrator.models import PeopleGroup, Person, UsageLine
from orchestrator.tests.company import ALL, CHAT, model, person
from orchestrator.tests.test_people_gateway import MODEL_ROUTES

pytestmark = [pytest.mark.ticket("MLX-206"), pytest.mark.django_db(transaction=True)]

USAGE = {"prompt_tokens": 120, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 100}}
_TEXT_ROUTES = [path for path, (mode, _request) in MODEL_ROUTES.items() if mode == "TEXT"]


def amounts(line: UsageLine) -> dict[str, Any]:
    """What a line counts, without the zeros."""
    names = (*usage.AMOUNTS, "is_estimate")
    return {name: getattr(line, name) for name in names if getattr(line, name)}


def sse(*payloads: Any, done: bool = True) -> list[bytes]:
    lines = [f"data: {json.dumps(payload)}\n\n".encode() for payload in payloads]
    return [*lines, b"data: [DONE]\n\n"] if done else lines


def said(text: str, **more: Any) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}], **more}


class Stream(httpx.AsyncByteStream):
    """A streamed answer. It can break after its last piece."""

    def __init__(self, pieces: list[bytes], breaks: bool = False) -> None:
        self.pieces, self.breaks = pieces, breaks

    async def __aiter__(self):
        for piece in self.pieces:
            yield piece
        if self.breaks:
            raise httpx.ReadError("the engine left")


@pytest.fixture()
def engine(upstream, monkeypatch):
    """Sets the next answers of the engine."""

    def answers(reply: httpx.Response | Exception) -> None:
        def _reply(_request: httpx.Request) -> httpx.Response:
            if isinstance(reply, Exception):
                raise reply
            return reply

        monkeypatch.setattr(upstream, "_reply", _reply)

    return answers


@pytest.mark.ac("MLX-206:AC1")
@pytest.mark.parametrize("path", _TEXT_ROUTES)
def test_a_request_gives_one_line_with_the_count_of_the_engine(app, upstream, usage_lines, path) -> None:
    model("Qwen")
    upstream.answer["usage"] = USAGE
    key = person("Ana", "qwen")
    ana = Person.objects.get()
    assert app.post(path, headers=key, **MODEL_ROUTES[path][1]("qwen")).status_code == 200
    [line] = usage_lines
    assert (line.person, line.key, line.group, line.model) == (ana.pk, ana.keys.get().pk, ana.main_group_id, "Qwen")
    assert amounts(line) == {"requests": 1, "tokens_read": 120, "tokens_cached": 100, "tokens_written": 30}
    assert {field.get_internal_type() for field in UsageLine._meta.fields if "Char" in field.get_internal_type()
            or "Text" in field.get_internal_type()} == {"CharField"}
    assert [field.name for field in UsageLine._meta.fields if field.get_internal_type() == "CharField"] == ["model"]


@pytest.mark.ac("MLX-206:AC1")
@pytest.mark.parametrize("path", _TEXT_ROUTES)
def test_a_streamed_answer_gives_one_line_too(app, engine, usage_lines, path) -> None:
    model("qwen")
    key = person("Ana", "qwen")
    end = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    engine(httpx.Response(200, stream=Stream(sse(said("He"), said("llo"), end, {"choices": [], "usage": USAGE}))))
    request = MODEL_ROUTES[path][1]("qwen")
    request["json"]["stream"] = True
    assert app.post(path, headers=key, **request).status_code == 200
    assert [amounts(line) for line in usage_lines] == [
        {"requests": 1, "tokens_read": 120, "tokens_cached": 100, "tokens_written": 30},
    ]


@pytest.mark.ac("MLX-206:AC2")
def test_a_line_keeps_the_main_group_of_that_time(app, usage_lines) -> None:
    model("qwen")
    key = person("Ana", "qwen")
    ana, first = Person.objects.get(), PeopleGroup.objects.get()
    second = people.add_group("boss", "second", ["qwen"])

    def ask() -> None:
        app.post("/v1/chat/completions", headers=key, json={"model": "qwen", "messages": CHAT})
        flush_gateway_timing_writes()  # Two threads cannot write in the database of the tests.

    ask()
    people.change_person("boss", ana, "Ana", is_app=False, groups=[first.pk, second.pk], main_group=second.pk)
    ask()
    assert [line.group for line in usage_lines] == [first.pk, second.pk]


@pytest.mark.ac("MLX-206:AC3")
@pytest.mark.ac("MLX-206:AC4")
def test_an_interrupted_answer_is_counted_for_what_was_written(app, engine, usage_lines) -> None:
    model("qwen")
    call = {"choices": [{"delta": {"tool_calls": [{"function": {"name": "find", "arguments": "x" * 36}}]}}]}
    thought = {"choices": [{"delta": {"reasoning_content": "Hm"}}]}
    engine(httpx.Response(200, stream=Stream(sse(thought, said("one"), said("two"), call, done=False), breaks=True)))
    long_question = [{"role": "user", "content": "a" * 400}]
    answer = app.post("/v1/chat/completions", headers=ALL, json={"model": "qwen", "messages": long_question, "stream": True})
    assert "stopped before its end" in answer.text
    [line] = usage_lines
    # 48 characters written: 12 tokens at least. 4 pieces came.
    assert (line.requests, line.tokens_written, line.is_estimate) == (1, 12, True)
    # 100 for the question. Nadir tells the model its name too.
    assert 100 < line.tokens_read < 300


@pytest.mark.ticket("MLX-238")
@pytest.mark.ac("MLX-238:AC1")
@pytest.mark.ac("MLX-238:AC2")
@pytest.mark.parametrize(("path", "question"), [
    ("/v1/chat/completions", {"messages": CHAT}),
    ("/v1/messages", {"messages": CHAT, "max_tokens": 9}),
    ("/v1/responses", {"input": "Hi"}),
    ("/api/chat", {"messages": CHAT}),
])
@pytest.mark.parametrize("done", [True, False])
def test_an_answer_that_ends_too_soon_ends_with_an_error(app, engine, usage_lines, path, question, done) -> None:
    """The connection closes normally: mlx-lm does it when it stops too."""
    model("qwen")
    engine(httpx.Response(200, stream=Stream(sse(said("one"), said("two"), done=done))))
    answer = app.post(path, headers=ALL, json={"model": "qwen", "stream": True, **question})
    assert ("stopped before its end" in answer.text) is not done
    [line] = usage_lines
    assert (line.requests, line.tokens_written > 0) == (1, True)


@pytest.mark.ac("MLX-206:AC3")
def test_an_app_that_leaves_is_counted_once(app, engine, usage_lines) -> None:
    """As Starlette does it: the answer is closed before its end."""
    import asyncio

    from orchestrator.gateway.router import CHAT_COMPLETIONS_PATH, GatewayTarget
    from orchestrator.gateway.services.http_proxy import proxy_sse_post

    engine(httpx.Response(200, stream=Stream(sse(said("one"), said("two"), said("three")))))
    target = GatewayTarget("demo", 1, "TEXT", "127.0.0.1", 11400, "demo", CHAT_COMPLETIONS_PATH)

    async def leave() -> None:
        answer = await proxy_sse_post(target, "http://127.0.0.1:11400/", {"messages": CHAT, "stream": True}, {})
        pieces = answer.body_iterator
        for _ in range(4):
            await anext(pieces)
        assert not usage_lines
        await pieces.aclose()
        await pieces.aclose()

    asyncio.run(leave())
    assert [line.tokens_written for line in usage_lines] == [2]


@pytest.mark.ac("MLX-206:AC3")
def test_a_word_that_stops_the_answer_counts_what_was_written(app, engine, usage_lines) -> None:
    model("qwen", "MULTIMODAL")
    engine(httpx.Response(200, stream=Stream(sse(said("one "), said("END"), said("never read")))))
    body = {"model": "qwen", "messages": CHAT, "stop": ["END"]}
    assert app.post("/v1/chat/completions", headers=ALL, json=body).json()["choices"][0]["message"]["content"] == "one "
    assert [(line.tokens_written, line.is_estimate) for line in usage_lines] == [(2, True)]


@pytest.mark.ac("MLX-206:AC3")
@pytest.mark.parametrize("reply, stream", [
    *((reply, stream) for stream in (False, True) for reply in (
        httpx.Response(400, json={"error": "no"}), httpx.Response(500, text="broken"), httpx.ConnectError("down"),
        httpx.ConnectTimeout("busy"),
    )),
    (httpx.Response(200, stream=Stream(sse({"error": {"message": "no"}}))), True),
])
def test_a_refused_request_is_not_counted(app, engine, usage_lines, reply, stream) -> None:
    model("qwen")
    engine(reply)
    app.post("/v1/chat/completions", headers=ALL, json={"model": "qwen", "messages": CHAT, "stream": stream})
    app.post("/v1/chat/completions", headers=ALL, json={"model": "ghost", "messages": CHAT, "stream": stream})
    app.post("/v1/chat/completions", headers={}, json={"model": "qwen", "messages": CHAT, "stream": stream})
    assert not usage_lines


@pytest.mark.ac("MLX-206:AC3")
def test_a_question_that_the_model_read_too_slowly_is_counted(app, engine, usage_lines) -> None:
    model("qwen")
    engine(httpx.ReadTimeout("slow"))
    question = {"model": "qwen", "messages": [{"role": "user", "content": "a" * 40}]}
    assert app.post("/v1/chat/completions", headers=ALL, json=question).status_code == 504
    assert [(line.tokens_read >= 10, line.tokens_written, line.is_estimate) for line in usage_lines] == [(True, 0, True)]


@pytest.mark.ac("MLX-206:AC4")
@pytest.mark.parametrize("path, answer, expected", [
    ("/v1/rerank", {"results": []}, {"requests": 1, "tokens_read": 1, "is_estimate": True}),
    ("/v1/embeddings", {"data": [], "usage": {"prompt_tokens": 3}}, {"requests": 1, "tokens_read": 3, "is_estimate": True}),
    ("/v1/completions", {"choices": []}, {"requests": 1, "tokens_read": 1, "is_estimate": True}),
])
def test_a_count_that_is_a_guess_says_so(app, upstream, usage_lines, path, answer, expected) -> None:
    mode, request = MODEL_ROUTES[path]
    model("demo", mode)
    upstream.answer = answer
    assert app.post(path, headers=ALL, **request("demo")).status_code == 200
    assert [amounts(line) for line in usage_lines] == [expected]


@pytest.mark.ac("MLX-206:AC5")
@pytest.mark.parametrize("path, headers, expected", [
    ("/v1/images/generations", {}, {"requests": 1, "images": 2}),
    ("/v1/images/edits", {}, {"requests": 1, "images": 2}),
    ("/v1/audio/speech", {}, {"requests": 1, "characters": 2}),
    ("/v1/audio/transcriptions", {"X-Nadir-Audio-Seconds": "12.345"}, {"requests": 1, "milliseconds": 12345}),
    ("/v1/audio/translations", {"X-Nadir-Audio-Seconds": "1"}, {"requests": 1, "milliseconds": 1000}),
    ("/v1/audio/transcriptions/stream", {"X-Nadir-Audio-Seconds": "2.5"}, {"requests": 1, "milliseconds": 2500}),
    ("/v1/audio/transcriptions", {}, {"requests": 1, "is_estimate": True}),
])
def test_images_and_sound_have_their_own_unit(app, engine, usage_lines, path, headers, expected) -> None:
    mode, request = MODEL_ROUTES[path]
    model("demo", mode)
    engine(httpx.Response(200, json={"data": [{"url": "a"}, {"url": "b"}]}, headers=headers))
    assert app.post(path, headers=ALL, **request("demo")).status_code == 200
    assert [amounts(line) for line in usage_lines] == [expected]


def test_only_the_administrator_can_ask_not_to_be_counted(app, usage_lines) -> None:
    """The benchmarks of Nadir. A person cannot hide what they use so."""
    model("qwen")
    key = person("Ana", "qwen")
    body = {"model": "qwen", "messages": CHAT}
    assert app.post("/v1/chat/completions?uncounted", headers=ALL, json=body).status_code == 200
    assert not usage_lines
    assert app.post("/v1/chat/completions?uncounted", headers=key, json=body).status_code == 200
    assert len(usage_lines) == 1


def test_an_overnight_job_is_counted_for_its_person(app, usage_lines) -> None:
    model("qwen")
    person("Ana", "qwen")
    ana = Person.objects.get()
    app.post("/v1/chat/completions", headers={**ALL, "X-Nadir-Person": str(ana.pk)}, json={"model": "qwen", "messages": CHAT})
    assert [(line.person, line.group, line.key) for line in usage_lines] == [(ana.pk, ana.main_group_id, None)]


@pytest.mark.ac("MLX-206:AC6")
def test_a_count_that_fails_does_not_break_the_answer(app, usage_lines, monkeypatch, caplog) -> None:
    model("qwen")

    def fail(_line: UsageLine) -> None:
        raise RuntimeError("broken")

    monkeypatch.setattr(usage, "record", fail)
    body = {"model": "qwen", "messages": CHAT}
    assert app.post("/v1/chat/completions", headers=ALL, json=body).status_code == 200
    assert "could not be counted" in caplog.text


def test_the_benchmarks_ask_not_to_be_counted(monkeypatch, tmp_path) -> None:
    from orchestrator import benchmark_service
    from orchestrator.models import BenchmarkRun
    from orchestrator.vendor import llmbench, lm_eval_runner, qualitybench

    asked: list[str] = []

    def post(url: str, **_request: Any) -> httpx.Response:
        asked.append(url)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(qualitybench.httpx, "post", post)
    qualitybench.run_suite_case("127.0.0.1", 11380, "qwen", {"id": "a", "prompt": "Hi"})
    asked += [part for part in lm_eval_runner.build_lm_eval_command("127.0.0.1", 11380, "qwen", tmp_path) if "base_url" in part]

    def measure(ask: Any, *_options: Any) -> dict[str, Any]:
        raise RuntimeError(ask)

    monkeypatch.setattr(benchmark_service, "ask_server", lambda _client, url, _model: asked.append(url))
    monkeypatch.setattr(benchmark_service, "measure_conversation", measure)
    params = {"host": "127.0.0.1", "port": 11380, "conversation": "chat"}
    benchmark_service.execute_conversation_benchmark(BenchmarkRun.objects.create(target_type="INSTANCE", model_id="qwen", params=params))
    monkeypatch.setenv("NADIR_BENCHMARK_ALLOW_CUSTOM_ENDPOINT", "true")
    monkeypatch.setattr(benchmark_service, "validate_benchmark_endpoint_host", lambda host: host)
    benchmark_service.execute_conversation_benchmark(BenchmarkRun.objects.create(target_type="ENDPOINT", model_id="qwen", params=params))
    assert [f"?{UNCOUNTED}" in url for url in asked] == [True, True, True, False]
    source = Path(llmbench.__file__).read_text(encoding="utf-8")
    assert source.count("/v1/chat/completions?uncounted") == source.count("/v1/chat/completions\"") + 2
