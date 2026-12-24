"""A blocked answer: the engine is closed before the app reads the end (MLX-235)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from orchestrator.gateway.protocol.ollama_translate import ollama_chat_stream_chunk
from orchestrator.gateway.services.anthropic_proxy import _translate_chat_sse_to_anthropic
from orchestrator.gateway.services.ollama_proxy import _translate_chat_sse
from orchestrator.gateway.services.responses_proxy import _translate_chat_sse_to_responses

pytestmark = pytest.mark.ticket("MLX-235")

REFUSAL = b'data: {"error": {"message": "This project is private.", "type": "invalid_request_error"}}\n\n'
TRANSLATORS = {
    "ollama": lambda chunks: _translate_chat_sse(chunks, client_model_alias="demo", stream_chunk=ollama_chat_stream_chunk),
    "anthropic": lambda chunks: _translate_chat_sse_to_anthropic(chunks, client_model_alias="demo"),
    "responses": lambda chunks: _translate_chat_sse_to_responses(chunks, client_model_alias="demo"),
}


@pytest.mark.ac("MLX-235:AC1")
@pytest.mark.ac("MLX-235:AC2")
@pytest.mark.parametrize("translate", TRANSLATORS.values(), ids=TRANSLATORS)
def test_the_engine_is_closed_before_the_end_of_a_blocked_answer(translate: Callable[[Any], Any]) -> None:
    notes: list[str] = []

    async def engine() -> AsyncIterator[bytes]:
        try:
            yield REFUSAL
            yield b"data: [DONE]\n\n"
        finally:
            notes.append("written")

    async def read() -> tuple[bytes, list[str]]:
        answer = [piece async for piece in translate(engine())]
        # Copied at once: a moment later, Python would have closed the engine by itself.
        return b"".join(answer), list(notes)

    answer, notes_at_the_end = asyncio.run(read())
    assert b"This project is private." in answer
    assert notes_at_the_end == ["written"]
