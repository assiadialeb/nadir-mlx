"""Behaviour of the functions simplified in the quality pass (MLX-155)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from orchestrator import batch_services, instance_health
from orchestrator.batch_services import BatchServiceError, cancel_batch_job
from orchestrator.gateway.protocol.ollama_translate import (
    OllamaUsage,
    ollama_chat_stream_chunk,
    ollama_generate_stream_chunk,
)
from orchestrator.image_model_loader import ImageRequest, generate_image_bytes
from orchestrator.models import GatewayBatchFile, GatewayBatchJob
from orchestrator.server_config_schema import (
    ADVANCED_FIELD_SPECS,
    AdvancedFieldSpec,
    _validate_advanced_value,
)

pytestmark = [pytest.mark.ticket("MLX-155"), pytest.mark.ac("MLX-155:AC2")]


@pytest.mark.parametrize(
    ("stream_chunk", "text_field"),
    [
        (ollama_chat_stream_chunk, "message"),
        (ollama_generate_stream_chunk, "response"),
    ],
)
def test_last_ollama_line_holds_the_token_counts(stream_chunk, text_field) -> None:
    line = json.loads(
        stream_chunk(
            client_model_alias="demo",
            content="",
            done=True,
            done_reason="stop",
            usage=OllamaUsage(prompt_eval_count=12, eval_count=0),
        )
    )

    assert text_field in line
    assert (line["prompt_eval_count"], line["eval_count"]) == (12, 0)


def test_ollama_error_is_sent_to_the_client() -> None:
    line = json.loads(
        ollama_generate_stream_chunk(
            client_model_alias="demo",
            content="",
            done=True,
            done_reason="error",
            error="upstream failed",
        )
    )

    assert (line["done_reason"], line["error"]) == ("error", "upstream failed")


def test_ollama_line_without_usage_has_no_token_count() -> None:
    line = json.loads(
        ollama_chat_stream_chunk(
            client_model_alias="demo",
            content="",
            done=False,
            message_extra={"thinking": "hmm"},
        )
    )

    assert line["message"] == {"role": "assistant", "content": "", "thinking": "hmm"}
    assert "eval_count" not in line


@pytest.mark.parametrize(
    ("use_guidance", "negative_prompt", "extra"),
    [
        (True, "blurry", {"guidance": 3.5, "negative_prompt": "blurry"}),
        (False, None, {}),
    ],
)
def test_image_request_reaches_the_model(use_guidance, negative_prompt, extra) -> None:
    model = MagicMock()
    model.generate_image.return_value.generation_time = 1.0
    model.generate_image.return_value.image.save = lambda buffer, format: buffer.write(b"png")
    profile = SimpleNamespace(scheduler="linear", use_guidance=use_guidance)
    request = ImageRequest(
        prompt="a fox",
        seed=7,
        num_inference_steps=4,
        width=512,
        height=256,
        guidance=3.5,
        negative_prompt=negative_prompt,
    )

    assert generate_image_bytes(model, profile, request) == b"png"
    model.generate_image.assert_called_once_with(
        prompt="a fox",
        seed=7,
        num_inference_steps=4,
        width=512,
        height=256,
        scheduler="linear",
        **extra,
    )


@pytest.mark.parametrize(("alive", "health"), [(True, "DEGRADED"), (False, "DOWN")])
def test_loading_instance_depends_on_its_process_only(alive, health) -> None:
    instance = SimpleNamespace(status="LOADING", pid=1, port=11400)
    with (
        patch.object(instance_health, "is_instance_process", return_value=alive),
        patch.object(instance_health, "_find_listener_pids") as listeners,
    ):
        assert instance_health.evaluate_instance_health(instance) == health
    listeners.assert_not_called()


@pytest.mark.parametrize(
    ("value_type", "good", "expected", "bad"),
    [
        ("object", {"a": 1}, {"a": 1}, "text"),
        ("string", "  name ", "name", "  "),
    ],
)
def test_advanced_object_and_text_values(value_type, good, expected, bad) -> None:
    spec = AdvancedFieldSpec(value_type=value_type, modes=frozenset({"TEXT"}))
    with patch.dict(ADVANCED_FIELD_SPECS, {"demo": spec}):
        assert _validate_advanced_value("demo", good, "TEXT") == expected
        with pytest.raises(ValueError, match="advanced.demo"):
            _validate_advanced_value("demo", bad, "TEXT")


@pytest.mark.django_db
def test_batch_finished_during_the_cancellation_is_reported(batch_files_tmp) -> None:
    record = batch_services.create_batch_file(
        purpose="batch",
        filename="in.jsonl",
        data=b'{"custom_id":"a","url":"/v1/chat/completions","body":{"model":"x","messages":[]}}\n',
    )
    assert isinstance(record, GatewayBatchFile)
    job = batch_services.create_batch_job(
        input_file_id=record.file_id, endpoint="/v1/chat/completions"
    )
    stale = GatewayBatchJob.objects.get(pk=job.pk)
    GatewayBatchJob.objects.filter(pk=job.pk).update(status=GatewayBatchJob.STATUS_COMPLETED)

    with patch.object(batch_services, "get_batch_job", return_value=stale):
        result = cancel_batch_job(job.batch_id)

    assert isinstance(result, BatchServiceError)
    assert result.status_code == 400
