"""Benchmarks of the specialized models: their name and their own reasoning (MLX-266)."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import pytest
from asgiref.sync import async_to_sync
from django.contrib.auth import get_user_model
from django.urls import reverse

from orchestrator import benchmark_results as results
from orchestrator import benchmark_selectors as selectors
from orchestrator import benchmark_service, quality_benchmark_service
from orchestrator.benchmark_history import compare_context, history_context
from orchestrator.mcp.server import mcp
from orchestrator.models import BenchmarkRun, InferenceInstance
from orchestrator.quality_settings import run_thinks, settings_of_test
from orchestrator.reasoning_levels import thinks
from orchestrator.vendor import llmbench

pytestmark = [pytest.mark.ticket("MLX-266"), pytest.mark.django_db]

NAMES = [
    {"name": "thinker", "reasoning": "on"},
    {"name": "quick", "reasoning": "off"},
    {"name": "Shop", "system_prompt": "Only talk about books."},
]
SPEED = {"results": [{"scenario": "medium_conc1", "summary": {"scenario": "medium_conc1", "tps_per_req_median": 40}}]}


@pytest.fixture(autouse=True)
def no_thread(settings, tmp_path):
    settings.MODELS_DIR = str(tmp_path)
    with patch.object(benchmark_service, "_start_benchmark_thread"):
        yield


@pytest.fixture
def server() -> InferenceInstance:
    return InferenceInstance.objects.create(
        model_name="Chat-4B", port=11440, launch_mode="TEXT", status="RUNNING",
        server_config={"model_id": "chat", "specialized": NAMES},
    )


@pytest.fixture
def user(client):
    client.force_login(get_user_model().objects.create_user("tester"))
    return client


def start(server: InferenceInstance, specialized: str = "", model_id: str = "", **values) -> BenchmarkRun:
    params = {"categories": ["medium"], "concurrency": [1], "num_requests": 5}
    return benchmark_service.start_benchmark(
        "INSTANCE", server.pk, None, None, model_id, params, specialized=specialized, **values)


def finished(server: InferenceInstance, specialized: str = "", **values) -> BenchmarkRun:
    run = start(server, specialized)
    BenchmarkRun.objects.filter(pk=run.pk).update(status="COMPLETED", completed_at=run.created_at, **values)
    run.refresh_from_db()
    return run


def command(run: BenchmarkRun, tmp_path) -> list[str]:
    return benchmark_service._build_command(run, tmp_path / "out.json")


@pytest.mark.ac("MLX-266:AC1")
def test_ac1_the_page_lists_the_names_under_their_model(user, server) -> None:
    html = user.get(reverse("benchmark")).content.decode()
    places = [html.index(f'value="{server.pk}{name}"') for name in ("", ":thinker", ":quick", ":Shop")]
    assert places == sorted(places)
    assert "thinker, specialized from Chat-4B" in html


@pytest.mark.ac("MLX-266:AC1")
def test_ac1_the_chosen_name_is_sent(user, server) -> None:
    user.post(reverse("start_benchmark"), {"target_type": "INSTANCE", "instance_id": f"{server.pk}:shop"})
    run = BenchmarkRun.objects.get()
    assert (run.instance, run.model_id) == (server, "Shop")
    assert run.params["specialized"] == {"name": "Shop", "reasoning": ""}


@pytest.mark.ac("MLX-266:AC1")
def test_ac1_the_model_itself_is_tested_as_before(user, server) -> None:
    user.post(reverse("start_benchmark"), {"target_type": "INSTANCE", "instance_id": str(server.pk)})
    run = BenchmarkRun.objects.get()
    assert run.model_id == "chat"
    assert "specialized" not in run.params


def test_a_written_name_wins_and_is_recognized(server) -> None:
    assert start(server, "quick", model_id="THINKER").params["specialized"]["name"] == "thinker"
    other = start(server, "quick", model_id="another")
    assert other.model_id == "another"
    assert "specialized" not in other.params


def test_a_name_removed_since_the_page_was_opened(user, server) -> None:
    answer = user.post(
        reverse("start_benchmark"), {"target_type": "INSTANCE", "instance_id": f"{server.pk}:gone"}, follow=True)
    assert "has no specialized model named" in answer.content.decode()
    assert not BenchmarkRun.objects.exists()


@pytest.mark.ac("MLX-266:AC2")
@pytest.mark.parametrize(("name", "kept"), [("thinker", True), ("quick", False), ("Shop", False), ("", False)])
def test_ac2_only_a_name_that_reasons_keeps_its_reasoning(server, tmp_path, name, kept) -> None:
    run = start(server, name)
    assert ("--keep-reasoning" in command(run, tmp_path)) is kept
    assert ("with reasoning" in results.settings_text(run)) is kept


@pytest.mark.ac("MLX-266:AC2")
@pytest.mark.parametrize("keep", [True, False])
def test_ac2_the_request_of_the_speed_test(monkeypatch, keep) -> None:
    sent = []

    async def answer(_client, _url, payload, _started, _limit):
        sent.append(payload)
        return 10, 20, 5.0, 0

    monkeypatch.setattr(llmbench, "_stream_chat_completion", answer)
    asyncio.run(llmbench.run_concurrent("http://127.0.0.1:1", "m", ["Hi"], 20, 1, 1, 0.0, True, keep))
    assert sent[0].get("chat_template_kwargs") == (None if keep else {"enable_thinking": False})


@pytest.mark.ac("MLX-266:AC3")
@pytest.mark.parametrize(
    ("server_thinks", "name", "expected"),
    [(False, "thinker", True), (True, "quick", False), (True, "Shop", True), (False, "Shop", False), (True, "", True)],
)
def test_ac3_the_quality_test_follows_the_name(server, server_thinks, name, expected) -> None:
    server.server_config["advanced"] = {"chat_template_args": {"enable_thinking": server_thinks}}
    server.save()
    run = start(server, name, benchmark_kind="QUALITY")
    service = "orchestrator.quality_benchmark_service"
    with (
        patch(f"{service}.run_lm_eval", return_value={"tasks": {}}),
        patch(f"{service}.run_platform_suites", return_value={"suites": {}}) as suites,
    ):
        quality_benchmark_service.execute_quality_benchmark(run)
    run.refresh_from_db()
    room = quality_benchmark_service.THINKING_MAX_TOKENS if expected else None
    assert suites.call_args.kwargs["max_tokens"] == room
    assert run.results["settings"]["thinks"] is expected


@pytest.mark.ac("MLX-266:AC3")
def test_ac3_a_model_that_always_thinks_still_does(server) -> None:
    server.launch_mode = "MULTIMODAL"
    with patch("orchestrator.reasoning_levels.reasoning_levels", return_value=("low", "high", "max")):
        assert thinks(server, "off")


def test_another_program_has_no_reasoning_to_follow() -> None:
    run = BenchmarkRun(target_type="ENDPOINT", model_id="llama", params={})
    assert not run_thinks(run)
    assert settings_of_test(run) == {"temperature": 0}


@pytest.mark.ac("MLX-266:AC4")
def test_ac4_the_name_is_shown_everywhere(user, server) -> None:
    run, base = finished(server, "thinker", results=SPEED), finished(server, results=SPEED)
    assert [row["model_name"] for row in history_context({})["rows"]] == ["Chat-4B", "thinker"]
    assert [row["model_name"] for row in history_context({"model": "thinker"})["rows"]] == ["thinker"]
    assert {row["label"] for row in results.speed_by_model([run, base])} == {"thinker", "Chat-4B"}
    labels = dict(compare_context({})["options"])
    assert labels[run.pk].startswith("thinker ")
    html = user.get(reverse("benchmark_detail", args=[run.pk])).content.decode()
    assert "Specialized from" in html
    assert "Specialized from" not in user.get(reverse("benchmark_detail", args=[base.pk])).content.decode()


@pytest.mark.ac("MLX-266:AC4")
def test_ac4_a_name_that_changed_keeps_its_results(server) -> None:
    run = finished(server, "thinker")
    server.server_config = {"model_id": "chat"}
    server.save()
    run.refresh_from_db()
    assert results.model_name(run) == "thinker"


@pytest.mark.ac("MLX-266:AC4")
def test_ac4_suggestions_never_mix_two_names(server) -> None:
    run, base = finished(server, "thinker"), finished(server)
    drafted = {**base.params, "draft_profile": {"draft_kind": "mtp"}}
    BenchmarkRun.objects.filter(pk=base.pk).update(params=drafted, endpoint_url="http://127.0.0.1:1")
    assert selectors.find_draft_ab_pairs(BenchmarkRun.objects.all()) == []
    assert selectors.find_comparison_candidates(BenchmarkRun.objects.all()) == []
    BenchmarkRun.objects.filter(pk=run.pk).update(params={**drafted, "specialized": run.params["specialized"]})
    same = finished(server, "thinker")
    assert [{a.pk, b.pk} for a, b in selectors.find_draft_ab_pairs(BenchmarkRun.objects.all())] == [{run.pk, same.pk}]


def call(server: InferenceInstance, **arguments) -> dict:
    content, _structured = async_to_sync(mcp.call_tool)("nadir_benchmark_start", {"instance_id": server.pk, **arguments})
    return json.loads(content[0].text)


@pytest.mark.ac("MLX-266:AC5")
def test_ac5_an_assistant_tests_a_specialized_model(server) -> None:
    data = call(server, specialized="thinker")["data"]
    assert (data["model_name"], data["specialized_model"]) == ("Chat-4B", "thinker")
    assert BenchmarkRun.objects.get().model_id == "thinker"


@pytest.mark.ac("MLX-266:AC5")
def test_ac5_an_unknown_name_is_refused(server) -> None:
    assert "Chat-4B has no specialized model named 'gone'." in json.dumps(call(server, specialized="gone"))
    assert not BenchmarkRun.objects.exists()
