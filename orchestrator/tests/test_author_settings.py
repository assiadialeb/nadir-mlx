"""Each model starts with the settings recommended by its author (MLX-191)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from orchestrator import answer_defaults, engine_sampling, server_manager
from orchestrator.answer_defaults import author_settings, launch_flags, longest_answer, values_in_use, values_when_empty
from orchestrator.benchmark_history import compare_context
from orchestrator.mcp.options import describe_options
from orchestrator.model_registry import load_model_registry
from orchestrator.models import BenchmarkRun, InferenceInstance
from orchestrator.quality_benchmark_service import execute_quality_benchmark
from orchestrator.quality_settings import comparison_warning, settings_of_test, settings_text
from orchestrator.registry_builder import EXTRA_FAMILIES
from orchestrator.server_config_schema import (
    build_default_server_config,
    parse_server_config_from_post,
    validate_and_normalize_server_config,
)

pytestmark = pytest.mark.ticket("MLX-191")

GEMMA = {"do_sample": True, "temperature": 1.0, "top_k": 64, "top_p": 0.95}
SHAPE = {"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128}
GB = 1024**3


@pytest.fixture
def model(tmp_path, settings):
    settings.MODELS_DIR = str(tmp_path)

    def make(name: str = "demo", written: object = GEMMA, **config) -> str:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "model.safetensors").write_bytes(b"x")
        (folder / "config.json").write_text(json.dumps({**SHAPE, "max_position_embeddings": 131072, **config}))
        if written is not None:
            text = written if isinstance(written, str) else json.dumps(written)
            (folder / "generation_config.json").write_text(text)
        return name

    with patch.object(answer_defaults, "gpu_limit_bytes", return_value=48 * GB):
        yield make


def command_of(name: str, mode: str, config: dict, models_dir: str) -> list[str]:
    with (
        patch.object(server_manager, "models_root_path", return_value=Path(models_dir)),
        patch.object(server_manager, "_get_python_bin", return_value="python"),
    ):
        return server_manager._build_launch_command(f"{models_dir}/{name}", 11400, mode, config, name)


def option(command: list[str], flag: str) -> str | None:
    return command[command.index(flag) + 1] if flag in command else None


# AC1: the author


@pytest.mark.ac("MLX-191:AC1")
@pytest.mark.parametrize("mode", ["TEXT", "MULTIMODAL"])
def test_a_server_starts_with_the_settings_of_the_author(model, settings, mode) -> None:
    name = model(written={**GEMMA, "repetition_penalty": 1.05})
    command = command_of(name, mode, build_default_server_config(mode, name), settings.MODELS_DIR)
    found = [option(command, flag) for flag in ("--temp", "--top-p", "--top-k", "--repetition-penalty")]
    assert found == ["1.0", "0.95", "64", "1.05"]


@pytest.mark.ac("MLX-191:AC1")
@pytest.mark.parametrize(
    ("written", "expected"),
    [
        (None, {}),
        ("not json", {}),
        ([1], {}),
        ({"temperature": None, "top_p": "0.9", "top_k": True}, {}),
        ({"temperature": 7, "top_p": -1, "repetition_penalty": 0}, {}),
        ('{"temperature": NaN, "top_p": Infinity}', {}),
        ({"do_sample": False, "temperature": 1.0, "top_k": 20}, {"temp": 0.0, "top_k": 20}),
        ({"temperature": 0.6}, {"temp": 0.6}),
    ],
)
def test_only_valid_values_are_read(tmp_path, model, written, expected) -> None:
    assert author_settings(tmp_path / model(written=written)) == expected


@pytest.mark.ac("MLX-191:AC1")
def test_a_model_without_folder_leaves_the_choice_to_the_engine(model) -> None:
    assert {row["source"] for row in values_when_empty("../out").values()} == {"engine", "this_mac"}
    assert launch_flags("absent", {}) == {"max-tokens": 2048}


@pytest.mark.ac("MLX-191:AC1")
def test_a_penalty_that_changes_nothing_is_not_sent(model) -> None:
    assert "repetition-penalty" not in launch_flags(model(written={"repetition_penalty": 1.0}), {})


# AC2: the order


@pytest.mark.ac("MLX-191:AC2")
@pytest.mark.parametrize("mode", ["TEXT", "MULTIMODAL"])
def test_the_options_of_the_server_win_over_the_author(model, settings, mode) -> None:
    config = validate_and_normalize_server_config(
        mode, {"max_tokens": 512, "advanced": {"temp": 0, "repetition_penalty": 1}}, name := model(written={**GEMMA, "repetition_penalty": 1.2}),
    )
    command = command_of(name, mode, config, settings.MODELS_DIR)
    assert float(option(command, "--temp")) == 0
    assert (option(command, "--top-k"), option(command, "--max-tokens")) == ("64", "512")
    assert "--repetition-penalty" not in command


@pytest.mark.ac("MLX-191:AC2")
def test_the_launchers_take_what_the_engine_does_not_know() -> None:
    argv = ["x", "--temp", "0.7", "--port", "1", "--top-k", "20", "--repetition-penalty", "1.1"]
    assert engine_sampling.take_flags(argv, ("repetition-penalty",)) == {"repetition-penalty": 1.1}
    assert engine_sampling.take_flags(argv, tuple(engine_sampling.FLAGS)) == {"temp": 0.7, "top-k": 20}
    assert argv == ["x", "--port", "1"]


@pytest.mark.ac("MLX-191:AC2")
@pytest.mark.parametrize(("body", "expected"), [({}, 1.1), ({"repetition_penalty": None}, 1.1), ({"repetition_penalty": 1.3}, 1.3)])
def test_the_app_wins_in_text(body, expected) -> None:
    class Handler:
        def validate_model_parameters(self) -> None:
            self.checked = self.repetition_penalty

    engine_sampling.install_in_mlx_lm(SimpleNamespace(APIHandler=Handler), 1.1)
    handler = Handler()
    handler.body, handler.repetition_penalty = body, body.get("repetition_penalty", 0.0)
    handler.validate_model_parameters()
    assert handler.checked == expected


@pytest.mark.ac("MLX-191:AC2")
def test_the_app_wins_in_multimodal() -> None:
    engine = SimpleNamespace(
        resolve_sampling_defaults=lambda config, **asked: tuple(config if v is None else v for v in asked.values()),
        _build_gen_args=lambda penalty: SimpleNamespace(repetition_penalty=penalty),
    )
    engine_sampling.install_in_mlx_vlm(engine, {"temp": 0.0, "repetition-penalty": 1.1})
    # The app, the option of the server, and what mlx-vlm reads in the file of the author.
    assert engine.resolve_sampling_defaults("author", temperature=0.4, top_p=0.5, top_k=3) == (0.4, 0.5, 3)
    assert engine.resolve_sampling_defaults("author") == (0.0, "author", "author")
    assert [engine._build_gen_args(value).repetition_penalty for value in (None, 1.4)] == [1.1, 1.4]


@pytest.mark.ac("MLX-191:AC2")
def test_an_engine_without_choice_is_left_as_it_is() -> None:
    engine = SimpleNamespace()
    engine_sampling.install_in_mlx_lm(engine, None)
    engine_sampling.install_in_mlx_vlm(engine, {})
    assert vars(engine) == {}


@pytest.mark.ac("MLX-191:AC2")
def test_the_form_and_the_json_store_the_same_options(model) -> None:
    name = model()
    form = {"config_temp": "0.35", "config_top_k": "40", "config_top_p": "", "config_advanced": '{"min_p": 0.1}'}
    from_form = parse_server_config_from_post(form, "TEXT", name)["advanced"]
    assert from_form == {
        "temp": 0.35, "top_k": 40, "min_p": 0.1, "chat_template_args": {"enable_thinking": False},
    }
    json_only = {"config_advanced": json.dumps(from_form)}
    assert parse_server_config_from_post(json_only, "TEXT", name)["advanced"] == from_form
    with pytest.raises(ValueError, match="maximum"):
        parse_server_config_from_post({"config_temp": "3"}, "MULTIMODAL", name)


# AC3: what is shown


@pytest.mark.ac("MLX-191:AC3")
def test_each_value_says_who_chose_it(model) -> None:
    rows = values_in_use(model(written={"temperature": 0.6}), {"max_tokens": 300, "advanced": {"top_k": 0}})
    assert rows["temp"] == {"value": 0.6, "source": "author"}
    assert rows["top_k"] == {"value": 0, "source": "options"}
    assert rows["top_p"] == {"value": 1.0, "source": "engine"}
    assert rows["max_tokens"] == {"value": 300, "source": "options"}


@pytest.mark.ac("MLX-191:AC3")
@pytest.mark.django_db
def test_the_assistant_sees_the_value_and_its_origin(model) -> None:
    server = InferenceInstance.objects.create(model_name=model(), port=11400, launch_mode="TEXT", server_config={})
    rows = {row["name"]: row for row in describe_options(server)["options"]}
    assert (rows["temp"]["value"], rows["temp"]["in_use"], rows["temp"]["chosen_by"]) == (None, 1.0, "author")
    assert (rows["max_tokens"]["in_use"], rows["max_tokens"]["chosen_by"]) == (8192, "this_mac")
    assert "in_use" not in rows["pinned"]


@pytest.mark.ac("MLX-191:AC3")
@pytest.mark.django_db
def test_the_options_page_receives_them(model, client, django_user_model) -> None:
    client.force_login(django_user_model.objects.create_user("u"))
    name = model(model_type="llama")
    server = InferenceInstance.objects.create(
        model_name=name, port=11400, launch_mode="MULTIMODAL", server_config={"max_kv_size": 8192})
    model("Kokoro-voice", model_type="kokoro")
    data = client.get("/servers/").context["page_data"]
    assert data["whenEmpty"]["models"].keys() == {name}
    assert data["whenEmpty"]["models"][name]["temp"] == {"value": 1.0, "source": "author"}
    assert data["whenEmpty"]["servers"][str(server.pk)]["max_tokens"]["value"] == 2048
    assert {"temp", "repetition_penalty"} <= {field["name"] for field in data["fields"]["MULTIMODAL"]} & set(data["sampling"])


# AC4: the longest answer


@pytest.mark.ac("MLX-191:AC4")
@pytest.mark.parametrize(
    ("memory", "context", "expected"),
    [(48 * GB, 131072, 8192), (8 * GB, 131072, 4096), (5 * GB, 131072, 2048), (3 * GB, 131072, 1024), (48 * GB, 8192, 4096)],
)
def test_the_longest_answer_follows_the_memory_and_the_model(model, memory, context, expected) -> None:
    name = model(max_position_embeddings=context)
    with (
        patch.object(answer_defaults, "gpu_limit_bytes", return_value=memory),
        patch.object(answer_defaults, "_estimate_weights_bytes", return_value=2 * GB),
    ):
        assert longest_answer(name) == expected


@pytest.mark.ac("MLX-191:AC4")
def test_without_the_limit_of_the_mac_a_share_of_its_memory_counts(model) -> None:
    name = model()
    with patch.object(answer_defaults, "gpu_limit_bytes", return_value=None):
        with patch.object(answer_defaults, "host_total_bytes", return_value=64 * GB):
            assert longest_answer(name) == 8192
        with patch.object(answer_defaults, "host_total_bytes", return_value=None):
            assert longest_answer(name) == 2048


@pytest.mark.ac("MLX-191:AC4")
@pytest.mark.ac("MLX-191:AC5")
def test_no_known_model_is_limited_any_more() -> None:
    for families in (load_model_registry()["families"], EXTRA_FAMILIES):
        for family in families.values():
            config = family.get("server_config") or {}
            assert config.get("max_tokens") != 512
            assert "max_kv_size" not in config


# AC6: the quality tests


def quality_run(server: InferenceInstance | None, **results) -> BenchmarkRun:
    return BenchmarkRun.objects.create(
        benchmark_kind="QUALITY", target_type="INSTANCE" if server else "ENDPOINT", instance=server, model_id="demo",
        endpoint_url="http://127.0.0.1:11380", params={"host": "127.0.0.1", "port": 11380},
        status="COMPLETED" if results else "PENDING", results=results,
    )


@pytest.mark.ac("MLX-191:AC6")
@pytest.mark.django_db
def test_a_quality_test_notes_its_settings(model) -> None:
    server = InferenceInstance.objects.create(
        model_name=model(written={"repetition_penalty": 1.05}), port=11400, launch_mode="TEXT", server_config={})
    run = quality_run(server)
    service = "orchestrator.quality_benchmark_service"
    with (
        patch(f"{service}.run_lm_eval", return_value={"tasks": {}}),
        patch(f"{service}.run_platform_suites", return_value={"suites": {}}),
    ):
        execute_quality_benchmark(run)
    run.refresh_from_db()
    assert run.results["settings"] == {"temperature": 0, "repetition_penalty": 1.05, "thinks": False}
    assert settings_of_test(quality_run(None)) == {"temperature": 0}


@pytest.mark.ac("MLX-191:AC6")
def test_the_settings_are_told_in_plain_words() -> None:
    assert settings_text({"temperature": 0}) == "Temperature 0, asked by the test"
    assert settings_text({"temperature": 0, "repetition_penalty": 1.05, "thinks": True}).endswith("1.05, with reasoning")
    assert settings_text(None).startswith("Not noted")


@pytest.mark.ac("MLX-191:AC6")
@pytest.mark.django_db
def test_the_comparison_warns_when_the_settings_differ(client, django_user_model) -> None:
    now = {"temperature": 0, "repetition_penalty": 1.0, "thinks": False}
    runs = [
        quality_run(None, metrics={"gsm8k_exact_match": 90.0}, **extra)
        for extra in ({}, {}, {"settings": now}, {"settings": {**now, "thinks": True}})
    ]
    speed = quality_run(None, results=[])

    def warning(first: BenchmarkRun, second: BenchmarkRun) -> str:
        return compare_context({"run_a": first.pk, "run_b": second.pk})["quality_warning"]

    assert warning(runs[0], runs[1]) == ""
    assert "not known" in warning(runs[0], runs[2])
    assert "with reasoning" in warning(runs[2], runs[3])
    assert warning(runs[2], speed) == ""
    assert comparison_warning(now, dict(now)) == ""
    client.force_login(django_user_model.objects.create_user("u"))
    assert b"without reasoning" in client.get(f"/benchmark/{runs[2].pk}/").content


@pytest.mark.ac("MLX-191:AC3")
@pytest.mark.django_db
def test_each_option_is_listed_once(model) -> None:
    server = InferenceInstance.objects.create(model_name=model(), port=11400, launch_mode="MULTIMODAL", server_config={})
    names = [row["name"] for row in describe_options(server)["options"]]
    assert len(names) == len(set(names))
