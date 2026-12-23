"""The models that always think: their level, and their quality tests (MLX-187)."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse
from fastapi.testclient import TestClient

from orchestrator import quality_benchmark_service as quality
from orchestrator.gateway.app import create_app
from orchestrator.gateway.selectors import _gateway_target_from_instance
from orchestrator.mcp.options import _check_changes, describe_options
from orchestrator.models import BenchmarkRun, InferenceInstance
from orchestrator.reasoning_levels import MISTRAL5_LEVELS, level_for, reasoning_levels, thinks
from orchestrator.server_config_schema import parse_server_config_from_post
from orchestrator.vendor.lm_eval_runner import build_lm_eval_command, count_empty_answers
from orchestrator.vendor.qualitybench import run_platform_suites

pytestmark = [pytest.mark.ticket("MLX-187"), pytest.mark.django_db]

MISTRAL5 = {"gdp": {"a": 1}, "hybrid_layer_pattern": "M-M*", "vision_encoder": {"hidden_size": 1}}


@pytest.fixture
def server(settings, tmp_path):
    """A server whose model is on the disk: always thinking or not."""
    settings.MODELS_DIR = str(tmp_path)

    def make(name: str = "Nemo", *, always: bool = True, mode: str = "MULTIMODAL", **config) -> InferenceInstance:
        folder = tmp_path / name
        folder.mkdir()
        file, content = ("params.json", MISTRAL5) if always else ("config.json", {"model_type": "qwen4_vlm"})
        (folder / file).write_text(json.dumps(content))
        return InferenceInstance.objects.create(
            model_name=name, port=11440, status="RUNNING", launch_mode=mode, server_config={"model_id": name, **config})
    return make


# Which models


@pytest.mark.ac("MLX-187:AC1")
def test_only_mistral_5_has_levels(server, tmp_path) -> None:
    server()
    server("Qwen", always=False)
    (tmp_path / "Converted").mkdir()
    (tmp_path / "Converted/config.json").write_text('{"model_type": "mistral5"}')
    (tmp_path / "Older").mkdir()
    (tmp_path / "Older/params.json").write_text('{"vision_encoder": {"a": 1}}')
    names = ("Nemo", "Converted", "Qwen", "Older", "Missing", "../Nemo")
    assert [reasoning_levels(name) for name in names] == [MISTRAL5_LEVELS, MISTRAL5_LEVELS, (), (), (), ()]


@pytest.mark.ac("MLX-187:AC1")
def test_the_options_know_which_field_to_show(server, client) -> None:
    server()
    server("Qwen", always=False)
    client.force_login(get_user_model().objects.create_user("levels"))
    models = [{"name": name, "disk_size_bytes": 1, "disk_size_label": "1 B", "has_launch_mode": True} for name in ("Nemo", "Qwen")]
    with patch("orchestrator.views.list_installed_models", return_value=models), \
            patch("orchestrator.views.refresh_instance_health"):
        data = client.get(reverse("servers")).context["page_data"]
    assert data["alwaysThink"] == ["Nemo"]
    fields = {mode: [field["name"] for field in fields] for mode, fields in data["fields"].items()}
    assert {"enable_thinking", "reasoning_effort"} <= set(fields["MULTIMODAL"])
    assert "reasoning_effort" not in fields["TEXT"]


@pytest.mark.ac("MLX-187:AC1")
def test_the_level_is_saved_and_checked() -> None:
    def save(level: str) -> dict:
        return parse_server_config_from_post({"config_reasoning_effort": level}, "MULTIMODAL", "Nemo")

    assert save("low")["reasoning_effort"] == "low"
    assert "reasoning_effort" not in save("")
    with pytest.raises(ValueError, match="Reasoning: invalid value"):
        save("none")


# Which level


@pytest.mark.ac("MLX-187:AC2")
@pytest.mark.parametrize(("chosen", "level"), [("low", "low"), ("max", "max"), ("", None)])
def test_the_chosen_level_when_the_app_does_not_say(chosen, level) -> None:
    for body in ({}, {"reasoning_effort": None}, {"thinking": {"type": "enabled"}}, {"think": True}, {"reasoning": "?"}):
        assert level_for(MISTRAL5_LEVELS, chosen, body) == level


@pytest.mark.ac("MLX-187:AC3")
@pytest.mark.parametrize(("body", "level"), [
    ({"reasoning_effort": "max"}, "max"), ({"reasoning_effort": "medium"}, "high"),
    ({"reasoning_effort": "XHigh"}, "max"), ({"reasoning_effort": "none"}, "low"),
    ({"reasoning": {"effort": "minimal"}}, "low"), ({"output_config": {"effort": "max"}}, "max"),
    ({"thinking": {"type": "disabled"}}, "low"), ({"think": False}, "low"), ({"think": "max"}, "max"),
    ({"chat_template_kwargs": {"reasoning_effort": "max"}}, "max"),
    ({"chat_template_kwargs": {"enable_thinking": False}}, "low"),
])
def test_the_app_decides_first(body, level) -> None:
    assert level_for(MISTRAL5_LEVELS, "high", body) == level
    assert level_for((), "high", body) is None


ROUTES = [
    ("/v1/chat/completions", {"reasoning_effort": "low"}),
    ("/v1/responses", {"input": "Hi", "reasoning": {"effort": "low"}}),
    ("/v1/messages", {"max_tokens": 9, "thinking": {"type": "disabled"}}),
    ("/api/chat", {"stream": False, "think": False}),
]


@pytest.mark.ac("MLX-187:AC2")
@pytest.mark.ac("MLX-187:AC3")
@pytest.mark.parametrize(("path", "asks"), ROUTES)
def test_every_route_gives_the_level_to_the_model(server, path, asks) -> None:
    def sent(target, extra: dict) -> dict:
        upstream = AsyncMock()
        upstream.post.return_value = httpx.Response(
            200, json={"choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}]},
            request=httpx.Request("POST", "http://127.0.0.1"))
        upstream.request.return_value = upstream.post.return_value
        with patch("orchestrator.lifecycle_services.ensure_instance_ready", return_value=target), \
                patch("orchestrator.lifecycle_services.touch_instance_last_used_at"), \
                patch("orchestrator.gateway.services.http_proxy.get_http_client", return_value=upstream):
            body = {"model": "m", "messages": [{"role": "user", "content": "Hi"}], **extra}
            answer = TestClient(create_app()).post(path, json=body)
        assert answer.status_code == 200, answer.text
        return (upstream.post.call_args or upstream.request.call_args).kwargs["json"]

    always = _gateway_target_from_instance(server(reasoning_effort="max"))
    silent = {key: value for key, value in asks.items() if key in ("input", "max_tokens", "stream")}
    assert sent(always, silent)["reasoning_effort"] == "max"
    assert sent(always, asks)["reasoning_effort"] == "low"
    other = _gateway_target_from_instance(server("Qwen", always=False, reasoning_effort="max"))
    assert "reasoning_effort" not in sent(other, asks)


@pytest.mark.ac("MLX-187:AC6")
def test_an_assistant_sees_the_setting_that_works(server) -> None:
    nemo, qwen = server(reasoning_effort="low"), server("Qwen", always=False)
    rows = {row["name"]: row for row in describe_options(nemo)["options"]}
    assert rows["reasoning_effort"]["value"] == "low"
    assert "enable_thinking" not in rows
    assert "reasoning_effort" not in {row["name"] for row in describe_options(qwen)["options"]}
    _check_changes(nemo, {"reasoning_effort": "max"})
    with pytest.raises(ValueError, match="unknown option"):
        _check_changes(qwen, {"reasoning_effort": "max"})


# Quality tests


@pytest.mark.ac("MLX-187:AC4")
def test_who_thinks(server) -> None:
    assert thinks(server())
    assert not thinks(server("Qwen", always=False))
    assert thinks(server("Switch", always=False, advanced={"enable_thinking": True}))
    assert thinks(server("Text", always=False, mode="TEXT", advanced={"chat_template_args": {"enable_thinking": True}}))


@pytest.mark.ac("MLX-187:AC4")
def test_the_public_tests_only_change_for_a_model_that_thinks(tmp_path) -> None:
    usual = build_lm_eval_command("127.0.0.1", 11380, "m", tmp_path)
    assert "--gen_kwargs" not in usual
    assert build_lm_eval_command("127.0.0.1", 11380, "m", tmp_path, max_tokens=4096) == [
        *usual, "--gen_kwargs", "max_gen_toks=4096"]


def _answer(content: str | None, reason: str) -> MagicMock:
    return MagicMock(json=lambda: {"choices": [{"message": {"content": content}, "finish_reason": reason}]})


@pytest.mark.ac("MLX-187:AC4")
@pytest.mark.ac("MLX-187:AC5")
def test_nadir_tests_count_the_unfinished_answers() -> None:
    answers = [_answer(None, "length"), _answer("blue but", "length"), *[_answer("YES", "stop")] * 8]
    with patch("orchestrator.vendor.qualitybench.httpx.post", side_effect=answers) as post:
        suite = run_platform_suites("127.0.0.1", 11380, "m", max_tokens=4096)["suites"]["text_platform"]
    assert suite["unfinished"] == 2
    assert suite["cases"][0]["response_preview"] == ""
    assert {call.kwargs["json"]["max_tokens"] for call in post.call_args_list} == {4096}
    with patch("orchestrator.vendor.qualitybench.httpx.post", return_value=_answer("YES", "stop")) as post:
        run_platform_suites("127.0.0.1", 11380, "m")
    assert max(call.kwargs["json"]["max_tokens"] for call in post.call_args_list) == 64


@pytest.mark.ac("MLX-187:AC5")
def test_the_empty_answers_of_the_public_tests(tmp_path) -> None:
    (tmp_path / "m").mkdir()
    lines = [{"resps": [[text]]} for text in ("", " \n", None, "42")]
    (tmp_path / "m/samples_gsm8k_1.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n\n")
    assert count_empty_answers(tmp_path) == 3


@pytest.mark.ac("MLX-187:AC4")
@pytest.mark.ac("MLX-187:AC5")
@pytest.mark.parametrize(("always", "limit"), [(True, 4096), (False, None)])
def test_the_result_says_what_was_cut(server, client, settings, tmp_path, always, limit) -> None:
    client.force_login(get_user_model().objects.create_user("levels"))
    run = BenchmarkRun.objects.create(
        benchmark_kind="QUALITY", target_type="INSTANCE", instance=server(always=always), model_id="Nemo",
        endpoint_url="http://127.0.0.1:11380/v1", params={"host": "127.0.0.1", "port": 11380})
    industry = {"tasks": {"gsm8k": {"exact_match": 0.4}}, "unfinished": 5}
    platform = {"suites": {"text_platform": {"pass_rate": 90.0, "unfinished": 1, "cases": []}}}
    with patch.object(quality, "run_lm_eval", return_value=industry) as public, \
            patch.object(quality, "run_platform_suites", return_value=platform) as ours, \
            patch.object(quality, "_quality_output_dir", return_value=tmp_path), \
            patch.object(quality, "_quality_artifact_path", return_value=tmp_path / "result.json"):
        quality.execute_quality_benchmark(run)
    assert public.call_args.kwargs["max_tokens"] == ours.call_args.kwargs["max_tokens"] == limit
    html = client.get(reverse("benchmark_detail", args=[run.pk])).content.decode()
    assert "6 answers were empty or cut" in html
    assert ("Up to 4096 tokens" in html) is always


@pytest.mark.ac("MLX-187:AC5")
def test_no_message_when_every_answer_is_complete() -> None:
    assert quality._phase_warnings({}, {"suites": {"text_platform": {"unfinished": 0}}}) == []
    assert "1 answer was" in quality._phase_warnings({"unfinished": 1}, {})[0]
