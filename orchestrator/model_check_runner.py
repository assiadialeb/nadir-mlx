"""Ask a few short questions to a quiet model, to know what it can really do (MLX-195).

The questions go straight to the server of the model: they are not in Activity, and they do not count as
a use, so they never keep a model awake. They stop at once when a request of the user comes.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import struct
import sys
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import timedelta
from functools import lru_cache
from typing import Any

import httpx
from django.db import close_old_connections
from django.utils import timezone

from orchestrator.gateway.protocol.chat_sse import ToolCallAccumulator
from orchestrator.gateway.router import CHAT_COMPLETIONS_PATH
from orchestrator.gateway.selectors import _downstream_model, _refuses_json
from orchestrator.gateway.upstream_concurrency import requests_in_progress
from orchestrator.instance_health import _NO_CERTIFICATES, _connect_host, _inference_auth_headers, should_skip_watchdog
from orchestrator.model_check import (
    IMAGES,
    JSON,
    LABELS,
    MOST_SECONDS,
    NO_THOUGHTS,
    TEXT,
    THINKS,
    TOOLS,
    forget_waiting,
    save_check,
    waiting_checks,
)
from orchestrator.model_utils import instance_reads_images
from orchestrator.models import BenchmarkRun, InferenceInstance
from orchestrator.process_state import OncePerProcess
from orchestrator.reasoning_levels import level_for, reasoning_levels
from orchestrator.security_utils import build_validated_http_url
from orchestrator.translation import SAMPLE, instance_languages

logger = logging.getLogger(__name__)

QUIET_SECONDS = 10.0
_LOOK_SECONDS = 2.0
# How long a request of the user can wait for the check to stop.
_GIVE_WAY_SECONDS = 0.1
_MOST_SECONDS_EACH = 20.0
_MOST_TOKENS = 300
_THOUGHT_MARKS = re.compile(r"</?think|<\|channel|\[THINK\]", re.I)
_loop = OncePerProcess()


@dataclass
class Answer:
    text: str = ""
    thoughts: str = ""
    is_refused: bool = False
    is_cut: bool = False
    calls: ToolCallAccumulator = field(default_factory=ToolCallAccumulator)


@dataclass(frozen=True)
class Question:
    """``verdict`` says if it works: None when the answer does not tell. ``is_enough``: no need to read the rest."""

    request: dict[str, Any]
    verdict: Callable[[Answer], bool | None]
    is_enough: Callable[[Answer], bool] = lambda answer: False


# --- The questions ---


def _user(content: Any) -> list[dict[str, Any]]:
    return [{"role": "user", "content": content}]


def _says(word: str) -> Callable[[Answer], bool]:
    return lambda answer: word in answer.text.casefold()


def _found(word: str) -> Callable[[Answer], bool | None]:
    """An answer that is cut before the word tells nothing."""
    return lambda answer: _says(word)(answer) or (None if answer.is_cut else False)


def _called_the_tool(answer: Answer) -> bool | None:
    calls = answer.calls.completed_calls()
    if calls:
        asked = calls[0]["function"]
        return asked["name"] == "get_weather" and _json_object(asked["arguments"]) is not None
    return None if answer.is_cut else False


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _kept_the_format(answer: Answer) -> bool | None:
    value = _json_object(answer.text)
    if value is None and answer.is_cut:
        return None
    return value is not None and set(value) == {"city", "country"}


_CITY = {
    "type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
    "required": ["city", "country"], "additionalProperties": False,
}
_WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Gives the weather of a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}}


@lru_cache(maxsize=1)
def _red_picture() -> str:
    """A red square, as a PNG in an address."""
    side = 224

    def part(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    lines = (b"\0" + b"\xff\0\0" * side) * side
    png = b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
    png += part(b"IDAT", zlib.compress(lines)) + part(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _thinking(instance: InferenceInstance, is_on: bool) -> dict[str, Any]:
    """Said as the gateway does: only a model that has levels understands a level."""
    levels = reasoning_levels(instance.model_name) if instance.launch_mode == "MULTIMODAL" else ()
    level = level_for(levels, "", {"reasoning_effort": "high" if is_on else "none"})
    return {"chat_template_kwargs": {"enable_thinking": is_on}, **({"reasoning_effort": level} if level else {})}


def _questions(instance: InferenceInstance) -> Iterator[tuple[str, Question]]:
    """The quickest and the most useful first."""
    if instance_languages(instance):
        yield TEXT, Question({"messages": [{"role": "user", "content": "Hello", **SAMPLE}]}, _found("bonjour"), _says("bonjour"))
        return
    quick = _thinking(instance, False)
    yield TEXT, Question(
        {"messages": _user("What is the capital of France? Answer in one word."), **quick}, _found("paris"), _says("paris"),
    )
    yield TOOLS, Question(
        {"messages": _user("What is the weather in Paris now? Use the tool."), "tools": [_WEATHER], **quick}, _called_the_tool,
    )
    # The gateway refuses a format for such a model.
    if not _refuses_json(instance):
        yield JSON, Question({
            "messages": _user("Give the capital of Japan and its country, in JSON."), **quick,
            "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": _CITY}},
        }, _kept_the_format)
    if instance_reads_images(instance):
        picture = [
            {"type": "image_url", "image_url": {"url": _red_picture()}},
            {"type": "text", "text": "What is the colour of this picture? Answer in one word."},
        ]
        yield IMAGES, Question({"messages": _user(picture), **quick}, _found("red"), _says("red"))
    yield THINKS, Question(
        {"messages": _user("Which is larger, 9.11 or 9.9?"), **_thinking(instance, True)},
        lambda answer: bool(answer.thoughts.strip()),
        lambda answer: bool(answer.thoughts.strip() or answer.text.strip()),
    )


# --- One question ---


async def _ask(instance: InferenceInstance, question: Question) -> Answer:
    url = build_validated_http_url(_connect_host(instance), instance.port, CHAT_COMPLETIONS_PATH)
    request = {
        "model": _downstream_model(instance, instance.model_name), "stream": True, "temperature": 0,
        "max_tokens": _MOST_TOKENS, **question.request,
    }
    answer = Answer()
    async with (
        httpx.AsyncClient(timeout=_MOST_SECONDS_EACH, trust_env=False, verify=_NO_CERTIFICATES) as client,
        client.stream("POST", url, json=request, headers=_inference_auth_headers()) as response,
    ):
        answer.is_refused = response.is_error
        async for line in response.aiter_lines():
            _read_line(line, answer)
            if answer.is_refused or question.is_enough(answer):
                break
    return answer


def _read_line(line: str, answer: Answer) -> None:
    chunk = _json_object(line.removeprefix("data:")) if line.startswith("data:") else None
    if chunk is None:
        return
    if chunk.get("error"):
        answer.is_refused = True
        return
    choice = (chunk.get("choices") or [{}])[0]
    delta = choice.get("delta") or {}
    answer.text += delta.get("content") or ""
    answer.thoughts += delta.get("reasoning_content") or delta.get("reasoning") or ""
    answer.calls.ingest(delta.get("tool_calls") or [])
    answer.is_cut = answer.is_cut or choice.get("finish_reason") == "length"


class _Interrupted(Exception):
    """The user needs the model, or it stopped."""


def _answer_unless(instance: InferenceInstance, question: Question, seconds: float) -> Answer | None:
    """The answer; None when it takes too long, or when the server cuts it.

    Raises:
        _Interrupted: the question was dropped, and the engine stops its answer. Or nobody listens:
            the server is stopping, and its next start asks again.
    """
    end = time.monotonic() + seconds
    with asyncio.Runner() as runner:
        task = runner.get_loop().create_task(_ask(instance, question))
        try:
            while not task.done():
                if _is_disturbed(instance):
                    raise _Interrupted
                if time.monotonic() >= end:
                    return None
                # The database is read between two turns: it cannot be from inside.
                runner.run(_turn(task))
            return task.result()
        except httpx.ConnectError:
            raise _Interrupted from None
        except httpx.HTTPError:
            return None
        finally:
            task.cancel()
            runner.run(asyncio.wait({task}))


async def _turn(task: asyncio.Task[Answer]) -> None:
    await asyncio.wait({task}, timeout=_GIVE_WAY_SECONDS)


# --- When ---


def _state(instance: InferenceInstance) -> tuple[Any, ...]:
    return instance.status, instance.pid, instance.last_used_at


def _is_disturbed(instance: InferenceInstance) -> bool:
    """A request came since the start of the check, a speed test runs, or the server stopped."""
    now = InferenceInstance.objects.filter(pk=instance.pk).values_list("status", "pid", "last_used_at").first()
    return now != _state(instance) or requests_in_progress(instance.pk) or _is_measuring()


def _is_measuring() -> bool:
    return BenchmarkRun.objects.filter(status="RUNNING").exists()


def _is_quiet(instance: InferenceInstance) -> bool:
    if requests_in_progress(instance.pk) or _is_measuring():
        return False
    last = instance.last_used_at
    return last is None or last <= timezone.now() - timedelta(seconds=QUIET_SECONDS)


def run_waiting_checks() -> None:
    """One look: check the servers that wait and that nobody uses."""
    for key, check in waiting_checks().items():
        waiting = check["waiting"]
        instance = InferenceInstance.objects.filter(pk=waiting["server"], pid=waiting["pid"], status="RUNNING").first()
        if instance is None:
            forget_waiting(key)
        elif _is_quiet(instance):
            run_check(key, check, instance)


def run_check(key: str, check: dict[str, Any], instance: InferenceInstance) -> None:
    """Ask what was not asked yet. After an interruption, the rest waits for the next quiet moment."""
    results = dict(check["results"])
    spent = float(check["spent"])
    is_done = True
    if _refuses_json(instance):
        results[JSON] = False
    for name, question in _questions(instance):
        left = MOST_SECONDS - spent
        if name in results or left <= 0:
            continue
        started = time.monotonic()
        try:
            answer = _answer_unless(instance, question, min(left, _MOST_SECONDS_EACH))
        except _Interrupted:
            is_done = False
            break
        finally:
            spent += time.monotonic() - started
        _note(results, name, question, answer)
    if not is_done and results == check["results"] and spent - check["spent"] < _GIVE_WAY_SECONDS:
        return  # Nothing new to keep.
    save_check(key, results, spent=spent, is_done=is_done)
    logger.info("Check of %s: %s", instance.model_name, _in_words(results) if is_done else "interrupted")


def _note(results: dict[str, bool | None], name: str, question: Question, answer: Answer | None) -> None:
    if answer is None:
        results[name] = None
        return
    results[name] = False if answer.is_refused else question.verdict(answer)
    if name == TEXT and not answer.is_refused and (answer.text or answer.thoughts):
        # This question asked for no reasoning.
        results[NO_THOUGHTS] = not (answer.thoughts.strip() or _THOUGHT_MARKS.search(answer.text))


def _in_words(results: dict[str, bool | None]) -> str:
    return ", ".join(f"{name}={results[name]}" for name in LABELS if name in results)


# --- The loop ---


def _look_again_and_again() -> None:
    from orchestrator.background_startup import wait_until_apps_ready

    wait_until_apps_ready()
    while True:
        try:
            run_waiting_checks()
        except Exception:
            logger.exception("The check of the models failed")
        finally:
            close_old_connections()
        time.sleep(_LOOK_SECONDS)


def start_model_checks_if_needed() -> None:
    """Once, in the program that owns the background work."""
    is_reloader = "runserver" in sys.argv and os.environ.get("RUN_MAIN") != "true"
    if should_skip_watchdog() or is_reloader:
        return
    with _loop.lock:
        if not _loop.done:
            _loop.done = True
            threading.Thread(target=_look_again_and_again, name="nadir-model-checks", daemon=True).start()
