"""A pretend monitoring tool for the tests: it reads what Nadir sends with the library of Google (MLX-201)."""

from __future__ import annotations

from typing import Any

import httpx
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

from orchestrator import monitoring, monitoring_sender, secret_store
from orchestrator.monitoring_sender import Sender

KEYS = {"public_key": "pk-lf-example", "secret_key": "sk-lf-example"}
LANGFUSE = {"tool": "langfuse", "address": "http://localhost:3000", **KEYS}

# The messages of opentelemetry-proto that Nadir uses: name, number and type of each field. "*": a list.
_MESSAGES = {
    "Request": "resource_spans:1:*ResourceSpans",
    "ResourceSpans": "resource:1:Resource scope_spans:2:*ScopeSpans",
    "Resource": "attributes:1:*KeyValue",
    "ScopeSpans": "scope:1:Scope spans:2:*Span",
    "Scope": "name:1:string",
    "Span": "trace_id:1:bytes span_id:2:bytes name:5:string kind:6:int32 start:7:fixed64 end:8:fixed64 "
            "attributes:9:*KeyValue status:15:Status",
    "Status": "message:2:string code:3:int32",
    "KeyValue": "key:1:string value:2:AnyValue",
    "AnyValue": "text:1:string flag:2:bool number:3:int64 real:4:double",
}


def _request_class() -> Any:
    kinds = descriptor_pb2.FieldDescriptorProto
    file = descriptor_pb2.FileDescriptorProto(name="nadir_otlp_test.proto", package="otlp", syntax="proto3")
    for name, content in _MESSAGES.items():
        message = file.message_type.add(name=name)
        for item in content.split():
            field, number, kind = item.split(":")
            label = kinds.LABEL_REPEATED if kind.startswith("*") else kinds.LABEL_OPTIONAL
            kind = kind.removeprefix("*")
            if kind in _MESSAGES:
                message.field.add(name=field, number=int(number), label=label, type=kinds.TYPE_MESSAGE, type_name=f".otlp.{kind}")
            else:
                message.field.add(name=field, number=int(number), label=label, type=getattr(kinds, f"TYPE_{kind.upper()}"))
        if name == "AnyValue":
            message.oneof_decl.add(name="value")
            for field in message.field:
                field.oneof_index = 0
    pool = descriptor_pool.DescriptorPool()
    pool.Add(file)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("otlp.Request"))


_Request = _request_class()


class QuietSender(Sender):
    """Nothing leaves before the test asks for it."""

    def _run(self) -> None:
        """No thread."""


class FakeTool:
    """What the tool received."""

    def __init__(self) -> None:
        self.answer: httpx.Response | Exception = httpx.Response(200, headers={"content-type": "application/json"})
        self.calls: list[tuple[str, dict[str, str], bytes]] = []
        self.sender = QuietSender()

    def post(self, url: str, *, content: bytes, headers: dict[str, str], timeout: float) -> httpx.Response:
        assert timeout <= 10
        self.calls.append((url, headers, content))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    @property
    def requests(self) -> list[Any]:
        return [_Request.FromString(content) for _url, _headers, content in self.calls]

    @property
    def spans(self) -> list[Any]:
        """All the requests that arrived, once those that wait are sent."""
        self.sender.send_waiting()
        return [
            span for request in self.requests for group in request.resource_spans
            for scope in group.scope_spans for span in scope.spans
        ]

    @property
    def raw(self) -> bytes:
        """Everything that left the Mac, headers and addresses included."""
        self.sender.send_waiting()
        return b"\n".join(part for url, headers, content in self.calls for part in (url.encode(), repr(headers).encode(), content))


def attributes(holder: Any) -> dict[str, Any]:
    return {item.key: getattr(item.value, item.value.WhichOneof("value")) for item in holder.attributes}


def install_tool(monkeypatch: Any, settings: Any, tmp_path: Any) -> FakeTool:
    """A tool, a Keychain in memory, and the files of Nadir in a temporary folder."""
    settings.NADIR_HOME = str(tmp_path)
    items: dict[str, str] = {}
    monkeypatch.delenv(monitoring.KEYS_NAME, raising=False)
    monkeypatch.setattr(secret_store, "_cache", {})
    monkeypatch.setattr(secret_store, "keychain_available", lambda: True)
    monkeypatch.setattr(secret_store, "_keychain_write", items.__setitem__)
    monkeypatch.setattr(secret_store, "_keychain_read", items.__getitem__)
    monkeypatch.setattr(secret_store, "_keychain_delete", items.pop)
    tool = FakeTool()
    tool.keychain = items
    monkeypatch.setattr(monitoring_sender.httpx, "post", tool.post)
    monkeypatch.setattr(monitoring_sender, "_senders", {monitoring.FIRST: tool.sender})
    return tool


def connect(**changes: str) -> None:
    monitoring.save_connection({**LANGFUSE, **changes})
    monitoring.turn(True)
