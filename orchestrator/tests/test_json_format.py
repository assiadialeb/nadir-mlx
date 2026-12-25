"""The JSON format of a request is imposed on the answer, by both engines (MLX-190)."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from orchestrator import json_format
from orchestrator.json_format import JsonFormat, compile_schema, install_in_mlx_lm, install_in_mlx_vlm, requested_schema

llguidance = pytest.importorskip("llguidance")

pytestmark = [pytest.mark.ticket("MLX-190"), pytest.mark.ac("MLX-190:AC5")]

# One token by byte, and special tokens after them.
BYTES = llguidance.LLTokenizer("byte")
END, THINK, THOUGHT, TOOL = BYTES.eos_token, 257, 258, 259
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}
FORMAT = {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}
PROMPT = [72, 105]


def imposed(**options) -> JsonFormat:
    options = {"end_tokens": {END}, "keep": lambda _logits, allowed: allowed, **options}
    return JsonFormat(compile_schema(SCHEMA, BYTES), **options)


def possible(rule: JsonFormat, tokens: list[int]) -> set[int]:
    """The tokens that can follow, after a call as the engines do it. All of them when nothing is imposed."""
    allowed = rule(np.array(tokens), np.zeros(BYTES.vocab_size, dtype=np.float32))
    return set(np.flatnonzero(allowed).tolist()) if allowed.dtype == bool else {-1}


def write(rule: JsonFormat, before: list[int], text: str) -> list[int]:
    for byte in text.encode():
        assert byte in possible(rule, before)
        before = [*before, byte]
    return before


def test_only_the_json_of_the_schema_can_be_written() -> None:
    rule = imposed()
    written = write(rule, PROMPT, '{"a": 12')
    after = possible(rule, written)
    assert ord("}") in after and ord("x") not in after and END not in after
    assert possible(rule, [*written, ord("}")]) == {END}
    assert possible(rule, [*written, ord("}"), END]) == {END}


@pytest.mark.parametrize("prompt", [[*PROMPT, THINK], [THINK, THOUGHT, *PROMPT, THINK, 65]])
def test_the_thoughts_stay_free_until_their_end(prompt) -> None:
    rule = imposed(thoughts=((THINK,), (THOUGHT,)))
    assert possible(rule, prompt) == {-1}
    assert possible(rule, [*prompt, 66]) == {-1}
    assert possible(rule, [*prompt, 66, THOUGHT]) == {ord("{")}


def test_a_model_can_open_its_thoughts_itself() -> None:
    rule = imposed(thoughts=((THINK, 116), (THOUGHT, 10)))
    assert possible(rule, PROMPT) == {ord("{"), THINK}
    assert possible(rule, [*PROMPT, THINK]) == {-1}
    assert possible(rule, [*PROMPT, THINK, 116, THOUGHT]) == {-1}
    assert possible(rule, [*PROMPT, THINK, 116, THOUGHT, 10]) == {ord("{")}


def test_closed_thoughts_are_not_opened_again() -> None:
    assert possible(imposed(thoughts=((THINK,), (THOUGHT,))), [*PROMPT, THINK, THOUGHT]) == {ord("{")}


def test_a_tool_can_be_called_instead_of_the_answer() -> None:
    rule = imposed(tool_token=TOOL)
    assert possible(rule, PROMPT) == {ord("{"), TOOL}
    assert possible(rule, [*PROMPT, TOOL]) == {-1}
    assert possible(rule, [*PROMPT, TOOL, 65]) == {-1}

    rule = imposed(tool_token=TOOL)
    assert TOOL not in possible(rule, write(rule, PROMPT, "{"))


def test_an_unexpected_token_does_not_stop_the_engine(caplog) -> None:
    rule = imposed()
    possible(rule, PROMPT)
    assert possible(rule, [*PROMPT, ord("x")]) == {END}
    assert "could not follow" in caplog.text


@pytest.mark.parametrize(("wanted", "schema"), [
    (None, None), ({"type": "text"}, None), ({"type": "json_object"}, {"type": "object"}), (FORMAT, SCHEMA),
])
def test_the_schema_of_a_request(wanted, schema) -> None:
    assert requested_schema(wanted) == schema


@pytest.mark.parametrize("wanted", ["json", {"type": "xml"}, {"type": "json_schema"}, {"type": "json_schema", "json_schema": {}}])
def test_a_format_that_does_not_exist_is_refused(wanted) -> None:
    with pytest.raises(ValueError, match="^response_format: "):
        requested_schema(wanted)


def test_a_schema_that_cannot_be_read_is_refused() -> None:
    with pytest.raises(ValueError, match="^response_format: .*banana"):
        compile_schema({"type": "banana"}, BYTES)


class Tokenizer:
    """What the engines know about the words of the model."""

    response_initial_state = None
    eos_token_id = END
    eos_token_ids = {END}
    think_start_tokens, think_end_tokens = (THINK,), (THOUGHT,)
    has_tool_calling = True
    tool_call_start_tokens: tuple[int, ...] = (TOOL,)
    _tokenizer = "words"

    def encode(self, _text: str, add_special_tokens: bool) -> list[int]:
        return [TOOL]


@pytest.fixture()
def words(monkeypatch):
    monkeypatch.setattr(json_format, "_guide", lambda _tokenizer: BYTES)
    monkeypatch.setattr(json_format.JsonFormat.__init__, "__kwdefaults__", {
        **json_format.JsonFormat.__init__.__kwdefaults__, "keep": lambda _logits, allowed: allowed,
    })
    return Tokenizer()


@pytest.fixture()
def text_engine():
    """The parts of ``mlx_lm.server`` that Nadir changes."""

    class APIHandler:
        def handle_chat_completions(self):
            return SimpleNamespace(tools=self.body.get("tools"))

    class ResponseGenerator:
        def _tokenize(self, tokenizer, request, args):
            return PROMPT

    server = SimpleNamespace(
        APIHandler=APIHandler, ResponseGenerator=ResponseGenerator, _make_logits_processors=lambda args: ["penalty"],
    )
    install_in_mlx_lm(server)

    def processors(body, tokenizer):
        handler, args = APIHandler(), SimpleNamespace()
        handler.body = body
        assert ResponseGenerator()._tokenize(tokenizer, handler.handle_chat_completions(), args) == PROMPT
        return server._make_logits_processors(args)

    return processors


def test_the_text_engine_reads_the_format(text_engine, words) -> None:
    assert text_engine({}, words) == ["penalty"]
    penalty, rule = text_engine({"response_format": FORMAT}, words)
    assert penalty == "penalty"
    assert possible(rule, PROMPT) == {ord("{"), THINK}
    rule = text_engine({"response_format": FORMAT, "tools": [{}]}, words)[1]
    assert possible(rule, PROMPT) == {ord("{"), THINK, TOOL}


@pytest.mark.parametrize("change", [{"response_initial_state": "analysis"}, {"tool_call_start_tokens": ()}])
def test_a_text_model_that_cannot_follow_a_format_says_so(text_engine, words, change) -> None:
    for name, value in change.items():
        setattr(words, name, value)
    with pytest.raises(ValueError, match="^response_format: "):
        text_engine({"response_format": FORMAT, "tools": [{}]}, words)


def test_a_vocabulary_that_cannot_be_read_says_so(text_engine, words, monkeypatch) -> None:
    def fail(_tokenizer):
        raise TypeError("slow tokenizer")

    monkeypatch.setattr(json_format, "_guide", fail)
    with pytest.raises(ValueError, match="^response_format: Nadir cannot"):
        text_engine({"response_format": FORMAT}, words)


@pytest.fixture()
def image_engine():
    """The parts of ``mlx_vlm.server`` that Nadir changes."""

    class ResponseGenerator:
        def _wrap_processors_until_thinking_done(self, args, processors):
            return [("wrapped", item) for item in processors]

    def extract(request):
        if request.response_format == "bad":
            raise ValueError("Unsupported")
        return json.dumps(SCHEMA) if request.response_format else None

    app = SimpleNamespace(_extract_response_format_schema=extract)
    tools = SimpleNamespace(
        _infer_tool_parser_from_processor=lambda _processor: "demo",
        load_tool_module=lambda _kind: SimpleNamespace(tool_call_start="<call>"),
    )
    generation = SimpleNamespace(ResponseGenerator=ResponseGenerator)
    install_in_mlx_vlm(app, generation, tools, lambda _tokenizer: ("", "", (THINK,), (THOUGHT,)))
    return SimpleNamespace(build=app._build_structured_logits_processors, wrap=ResponseGenerator()._wrap_processors_until_thinking_done)


@pytest.mark.parametrize(("options", "expected"), [
    ({}, {ord("{"), THINK}),
    ({"tools": [{}]}, {ord("{"), THINK, TOOL}),
    ({"tools": [{}], "tool_choice": "none"}, {ord("{"), THINK}),
])
def test_the_multimodal_engine_keeps_the_thoughts_and_the_tools(image_engine, words, options, expected) -> None:
    rules = image_engine.build(SimpleNamespace(response_format="yes", **options), SimpleNamespace(tokenizer=words))
    assert possible(rules[0], PROMPT) == expected
    assert image_engine.wrap(None, rules) == rules
    assert image_engine.wrap(None, ["other", *rules]) == [("wrapped", "other"), *rules]


def test_the_multimodal_engine_without_a_format_or_with_a_bad_one(image_engine, words) -> None:
    assert image_engine.build(SimpleNamespace(response_format=None), words) is None
    with pytest.raises(HTTPException) as caught:
        image_engine.build(SimpleNamespace(response_format="bad"), words)
    assert (caught.value.status_code, caught.value.detail) == (400, "response_format: Unsupported")


def test_the_launchers_install_the_format(monkeypatch) -> None:
    from orchestrator import mlx_launcher, mlx_vlm_launcher

    server = SimpleNamespace(started=0, ResponseGenerator=type("ResponseGenerator", (), {"_run_generate": None}))
    server.main = lambda: setattr(server, "started", server.started + 1)
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(server=server))
    monkeypatch.setitem(sys.modules, "mlx_lm.server", server)
    monkeypatch.setitem(sys.modules, "mlx_lm.tokenizer_utils", SimpleNamespace(_infer_thinking="thinking"))
    monkeypatch.setattr(mlx_launcher, "install_auto_fix_mistral_regex", lambda: None)
    monkeypatch.setattr(mlx_launcher, "refuse_model_code", lambda _argv: None)
    monkeypatch.setattr(sys, "argv", ["launcher"])
    installed: list[tuple] = []
    monkeypatch.setattr(json_format, "install_in_mlx_lm", lambda *parts: installed.append(parts))
    monkeypatch.setattr(json_format, "install_in_mlx_vlm", lambda *parts: installed.append(parts))
    monkeypatch.setattr(mlx_vlm_launcher.importlib, "import_module", lambda name: name)
    monkeypatch.setattr(mlx_vlm_launcher.engine_mtp, "answer_json_without_draft_in_mlx_vlm", installed.append)
    mlx_launcher.main()
    mlx_vlm_launcher._install_json_format()
    assert server.started == 1
    assert installed == [(server,), "mlx_vlm.server.generation", ("mlx_vlm.server.app", "mlx_vlm.server.generation", "mlx_vlm.tools", "thinking")]


def test_the_engine_keeps_the_allowed_tokens(monkeypatch) -> None:
    """With numpy in place of MLX, which only exists on a Mac: both have the same functions."""
    core = SimpleNamespace(where=np.where, array=np.array)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    kept = json_format._keep_allowed(np.array([[1.0, 2.0]], dtype=np.float32), np.array([False, True]))
    assert kept.tolist() == [[-float("inf"), 2.0]]
