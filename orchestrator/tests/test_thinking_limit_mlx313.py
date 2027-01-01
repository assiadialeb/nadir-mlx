"""The limit of reasoning that an app asks for reaches the engine, where it reads it (MLX-313)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from orchestrator.gateway.selectors import _gateway_target_from_instance
from orchestrator.models import InferenceInstance
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import MULTIMODAL, TEXT, gateway

pytestmark = [pytest.mark.ticket("MLX-313"), pytest.mark.django_db]

HELLO = [{"role": "user", "content": "Hi"}]
CHAT, RESPONSES, MESSAGES = "/v1/chat/completions", "/v1/responses", "/v1/messages"


@pytest.fixture
def sent(monkeypatch):
    """What the engine receives for a request."""
    engine = fake_engine.install(monkeypatch)

    def send(path: str, target=MULTIMODAL, **options) -> dict:
        engine.target = target
        question = {"input": "Hi"} if path == RESPONSES else {"messages": HELLO, "max_tokens": 50}
        answer = gateway().post(f"http://testserver{path}", json={"model": "demo", **question, **options})
        assert answer.status_code == 200, answer.text
        return engine.sent
    return send


@pytest.mark.ac("MLX-313:AC2")
@pytest.mark.parametrize(("path", "options", "limit"), [
    (CHAT, {"reasoning_effort": "low"}, 1024),
    (CHAT, {"chat_template_kwargs": {"enable_thinking": True, "thinking_budget": 300}}, 300),
    (CHAT, {"thinking_budget": 200}, 200),
    (RESPONSES, {"reasoning": {"effort": "medium"}}, 8192),
    (MESSAGES, {"thinking": {"type": "enabled", "budget_tokens": 2000}}, 2000),
    (MESSAGES, {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}, 1024),
])
def test_ac2_the_limit_of_the_app_is_where_the_engine_reads_it(sent, path, options, limit) -> None:
    assert sent(path, **options)["thinking_budget"] == limit


@pytest.mark.ac("MLX-313:AC3")
@pytest.mark.parametrize(("asked", "limit"), [("low", 1024), ("medium", 3072), ("high", 3072)])
def test_ac3_an_app_never_goes_above_the_limit_of_the_options(sent, asked, limit) -> None:
    assert sent(CHAT, replace(MULTIMODAL, thinking_limit=3072), reasoning_effort=asked)["thinking_budget"] == limit


@pytest.mark.ac("MLX-313:AC3")
@pytest.mark.parametrize("options", [{}, {"reasoning_effort": "none"}, {"reasoning_effort": "max"}])
def test_ac3_without_a_number_the_engine_keeps_the_limit_of_the_options(sent, options) -> None:
    assert "thinking_budget" not in sent(CHAT, replace(MULTIMODAL, thinking_limit=3072), **options)


@pytest.mark.ac("MLX-313:AC2")
def test_ac2_a_level_is_not_cut_and_a_text_model_receives_no_limit(sent) -> None:
    always = sent(CHAT, replace(MULTIMODAL, reasoning_levels=("low", "high", "max")), reasoning_effort="low")
    assert always["reasoning_effort"] == "low"
    assert "thinking_budget" not in always
    assert "thinking_budget" not in sent(CHAT, TEXT, reasoning_effort="low")


@pytest.mark.ac("MLX-313:AC3")
@pytest.mark.parametrize(("config", "limit"), [({"advanced": {"thinking_budget": 3072}}, 3072), ({}, None)])
def test_ac3_the_limit_comes_from_the_options(config, limit) -> None:
    model = InferenceInstance(pk=1, model_name="Model", port=11440, launch_mode="MULTIMODAL", server_config=config)
    assert _gateway_target_from_instance(model).thinking_limit == limit
