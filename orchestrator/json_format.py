"""Impose the JSON format of a request on the answer of a model (MLX-190).

At each step, llguidance says which tokens can follow, and the others are forbidden. The thoughts of
the model stay free, and so does the call of a tool. mlx-lm does not read ``response_format`` at all,
and mlx-vlm forgets it when a model thinks with other marks than ``<think>``, or has tools.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any, Callable

import numpy as np
from fastapi import HTTPException

logger = logging.getLogger(__name__)

# The start of each refusal: the gateway turns such an error into a 400 that names the field.
FIELD = "response_format"


def requested_schema(response_format: Any) -> dict[str, Any] | None:
    """The JSON schema that the request wants, or None for a free text."""
    if response_format is None:
        return None
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    if kind == "text":
        return None
    if kind == "json_object":
        return {"type": "object"}
    if kind != "json_schema":
        raise ValueError(f"{FIELD}: must have the type text, json_object or json_schema.")
    schema = (response_format.get("json_schema") or {}).get("schema")
    if not isinstance(schema, dict):
        raise ValueError(f"{FIELD}: json_schema.schema is missing.")
    return schema


def compile_schema(schema: dict[str, Any] | str, tokenizer: Any) -> Any:
    """What follows the answer of one request. A schema that cannot be read is refused."""
    from llguidance import JsonCompiler, LLMatcher

    try:
        # One way to write the spaces: a small model can otherwise write some without an end.
        grammar = JsonCompiler(separators=(", ", ": "), whitespace_pattern="").compile(
            schema if isinstance(schema, str) else json.dumps(schema)
        )
        matcher = LLMatcher(tokenizer, grammar)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{FIELD}: {str(exc)[:300]}") from None
    if matcher.is_error():
        raise ValueError(f"{FIELD}: {matcher.get_error()[:300]}")
    return matcher


def _keep_allowed(logits: Any, allowed: np.ndarray) -> Any:
    import mlx.core as mx

    return mx.where(mx.array(allowed), logits, mx.array(-float("inf"), logits.dtype))


class JsonFormat:
    """Called by the engine before each token. It must never fail: an error here stops the engine."""

    def __init__(
        self,
        matcher: Any,
        *,
        end_tokens: set[int],
        thoughts: tuple[tuple[int, ...], tuple[int, ...]] = ((), ()),
        tool_token: int | None = None,
        keep: Callable[[Any, np.ndarray], Any] = _keep_allowed,
    ) -> None:
        self._matcher = matcher
        self._end_tokens = sorted(end_tokens)
        self._think_start, self._think_end = thoughts
        self._tool_token = tool_token
        self._keep = keep
        self._seen: tuple[int, ...] = ()
        # Before the JSON: the first token of what the model can write instead of it.
        self._exits: set[int] = set()
        self._state = ""

    def __call__(self, tokens: Any, logits: Any) -> Any:
        if self._state:
            return self.process_last_token(int(tokens[-1]), logits)
        self._read_prompt(tokens.tolist())
        return self._constrain(logits)

    def process_last_token(self, token: int, logits: Any) -> Any:
        """The same without the whole text: mlx-vlm prefers it, and a long conversation costs less."""
        self._follow(token)
        return self._constrain(logits)

    def _read_prompt(self, tokens: list[int]) -> None:
        """Did the prompt open the thoughts of the model, or close them?"""
        opened, closed = _last(tokens, self._think_start), _last(tokens, self._think_end)
        self._state = "thinking" if opened > closed else "json"
        self._exits = {token for token in (self._tool_token,) if token is not None}
        if self._think_start and opened == closed:
            self._exits.add(self._think_start[0])

    def _follow(self, token: int) -> None:
        """The token that the model has just written."""
        if self._state == "thinking":
            self._seen = (*self._seen, token)[-len(self._think_end):]
            if self._seen == self._think_end:
                self._state = "json"
                self._exits.discard(self._think_start[0])
            return
        if self._state == "free" or self._matcher.is_stopped():
            return
        if token in self._exits and not self._matcher.validate_tokens([token]):
            self._state = "free" if token == self._tool_token else "thinking"
            return
        self._exits = set()
        if not self._matcher.consume_token(token):
            logger.error("The JSON format could not follow the answer: %s", self._matcher.get_error()[:300])

    def _constrain(self, logits: Any) -> Any:
        if self._state != "json":
            return logits
        allowed = np.zeros(logits.shape[-1], dtype=bool)
        if self._matcher.is_stopped():
            allowed[self._end_tokens] = True
        else:
            mask = np.frombuffer(self._matcher.compute_bitmask(), dtype=np.uint8)
            bits = np.unpackbits(mask, bitorder="little")[: len(allowed)]
            allowed[: len(bits)] = bits
            allowed[list(self._exits)] = True
        return self._keep(logits, allowed)


def _last(tokens: list[int], mark: tuple[int, ...]) -> int:
    """The last place of a mark in the text, or -1."""
    size = len(mark)
    places = range(len(tokens) - size, -1, -1) if size else ()
    return next((at for at in places if tuple(tokens[at:at + size]) == mark), -1)


@lru_cache(maxsize=2)
def _guide(tokenizer: Any) -> Any:
    """Reads the whole vocabulary: more than one second, so once by model."""
    from llguidance.hf import from_tokenizer

    return from_tokenizer(tokenizer)


def json_format_for(
    schema: dict[str, Any],
    tokenizer: Any,
    *,
    end_tokens: set[int],
    thoughts: tuple[Any, Any],
    tool_start: Any = None,
) -> JsonFormat:
    """What imposes the schema on the next answer of this model. ``tool_start`` is None without a tool."""
    try:
        guide = _guide(tokenizer)
    except (TypeError, ValueError) as exc:
        logger.warning("No JSON format with this tokenizer: %s", exc)
        raise ValueError(f"{FIELD}: Nadir cannot impose a JSON format on this model.") from None
    if tool_start is not None and not tool_start:
        raise ValueError(f"{FIELD}: this model cannot use tools and a JSON format in the same request.")
    start, end = (tuple(mark or ()) for mark in thoughts)
    return JsonFormat(
        compile_schema(schema, guide),
        end_tokens=end_tokens,
        thoughts=(start, end) if start and end else ((), ()),
        tool_token=tool_start[0] if tool_start else None,
    )


def install_in_mlx_lm(server: Any) -> None:
    """Teach ``response_format`` to ``mlx_lm.server``."""
    read_chat = server.APIHandler.handle_chat_completions
    tokenize = server.ResponseGenerator._tokenize
    make_processors = server._make_logits_processors

    def handle_chat_completions(self: Any) -> Any:
        request = read_chat(self)
        request.json_schema = requested_schema(self.body.get("response_format"))
        return request

    def _tokenize(self: Any, tokenizer: Any, request: Any, args: Any) -> Any:
        schema = getattr(request, "json_schema", None)
        args.json_format = _for_mlx_lm(schema, tokenizer, request.tools) if schema is not None else None
        return tokenize(self, tokenizer, request, args)

    def _make_logits_processors(args: Any) -> list[Any]:
        json_format = getattr(args, "json_format", None)
        return [*(make_processors(args) or []), *([json_format] if json_format else [])]

    server.APIHandler.handle_chat_completions = handle_chat_completions
    server.ResponseGenerator._tokenize = _tokenize
    server._make_logits_processors = _make_logits_processors


def _for_mlx_lm(schema: dict[str, Any], tokenizer: Any, tools: Any) -> JsonFormat:
    if tokenizer.response_initial_state is not None:
        # Its answers have parts with marks between them: a JSON alone would not be one of them.
        raise ValueError(f"{FIELD}: Nadir cannot impose a JSON format on this model in Text mode.")
    return json_format_for(
        schema,
        tokenizer._tokenizer,
        end_tokens=set(tokenizer.eos_token_ids),
        thoughts=(tokenizer.think_start_tokens, tokenizer.think_end_tokens),
        tool_start=(tokenizer.tool_call_start_tokens or ()) if tools and tokenizer.has_tool_calling else None,
    )


def install_in_mlx_vlm(app: Any, generation: Any, tools: Any, infer_thinking: Callable[[Any], Any]) -> None:
    """Replace what ``mlx_vlm.server`` does with ``response_format``."""
    wrap = generation.ResponseGenerator._wrap_processors_until_thinking_done

    def _build_structured_logits_processors(request: Any, processor: Any) -> list[JsonFormat] | None:
        try:
            schema = app._extract_response_format_schema(request)
            return None if schema is None else [_for_mlx_vlm(schema, request, processor, tools, infer_thinking)]
        except ValueError as exc:
            # A ValueError would become a 500 there.
            raise HTTPException(status_code=400, detail=f"{FIELD}: {str(exc).removeprefix(f'{FIELD}: ')}") from None

    def _wrap_processors_until_thinking_done(self: Any, args: Any, processors: list[Any]) -> list[Any]:
        """The format follows the thoughts itself."""
        ours = [item for item in processors if isinstance(item, JsonFormat)]
        others = [item for item in processors if not isinstance(item, JsonFormat)]
        return [*(wrap(self, args, others) if others else []), *ours]

    app._build_structured_logits_processors = _build_structured_logits_processors
    generation.ResponseGenerator._wrap_processors_until_thinking_done = _wrap_processors_until_thinking_done


def _for_mlx_vlm(
    schema: dict[str, Any], request: Any, processor: Any, tools: Any, infer_thinking: Callable[[Any], Any],
) -> JsonFormat:
    tokenizer = getattr(processor, "tokenizer", processor)
    kind = None
    if getattr(request, "tools", None) and getattr(request, "tool_choice", None) != "none":
        kind = tools._infer_tool_parser_from_processor(processor)
    mark = tools.load_tool_module(kind).tool_call_start if kind else None
    return json_format_for(
        schema,
        tokenizer,
        end_tokens={tokenizer.eos_token_id},
        thoughts=infer_thinking(tokenizer)[2:],
        tool_start=mark if mark is None else tokenizer.encode(mark, add_special_tokens=False),
    )
