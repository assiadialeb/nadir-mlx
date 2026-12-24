"""Write traces in the format of OpenTelemetry (OTLP, protobuf), the one that every monitoring tool reads (MLX-201).

Only what Nadir sends: a few messages of ``opentelemetry/proto/trace/v1/trace.proto``. The numbers are those of
their fields, and never change.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

CONTENT_TYPE = "application/x-protobuf"
Value = str | bool | int | float
_VARINT, _FIXED64, _BYTES = 0, 1, 2
_KIND_CLIENT = 3
_STATUS_OK, _STATUS_ERROR = 1, 2


@dataclass(frozen=True)
class Span:
    """One request, from ``start`` to ``end`` in nanoseconds since 1970."""

    trace_id: bytes
    span_id: bytes
    name: str
    start: int
    end: int
    attributes: Mapping[str, Value] = field(default_factory=dict)
    # Apart from the measures: they can be forgotten while the measures still leave.
    texts: Mapping[str, Value] = field(default_factory=dict)
    # Who asked and what it costs, apart too: each tool has its own choice (MLX-234).
    usage: Mapping[str, Value] = field(default_factory=dict)
    # Empty when the request went well.
    error: str = ""


def export_request(spans: Iterable[Span], resource: Mapping[str, Value]) -> bytes:
    """An ``ExportTraceServiceRequest``."""
    scope = _message(1, _text(1, "nadir"))
    scope_spans = scope + b"".join(_message(2, _span(span)) for span in spans)
    return _message(1, _message(1, _attributes(1, resource)) + _message(2, scope_spans))


def _span(span: Span) -> bytes:
    status = _text(2, span.error) + _number(3, _STATUS_ERROR if span.error else _STATUS_OK)
    return b"".join((
        _message(1, span.trace_id),
        _message(2, span.span_id),
        _text(5, span.name),
        _number(6, _KIND_CLIENT),
        _tag(7, _FIXED64) + struct.pack("<Q", span.start),
        _tag(8, _FIXED64) + struct.pack("<Q", span.end),
        _attributes(9, {**span.attributes, **span.usage, **span.texts}),
        _message(15, status),
    ))


def _attributes(number: int, values: Mapping[str, Value]) -> bytes:
    return b"".join(_message(number, _text(1, key) + _message(2, _value(value))) for key, value in values.items())


def _value(value: Value) -> bytes:
    if isinstance(value, str):
        return _text(1, value)
    if isinstance(value, bool):
        return _number(2, int(value))
    if isinstance(value, int):
        return _number(3, value)
    return _tag(4, _FIXED64) + struct.pack("<d", value)


def _text(number: int, text: str) -> bytes:
    return _message(number, text.encode("utf-8", errors="replace"))


def _message(number: int, content: bytes) -> bytes:
    return _tag(number, _BYTES) + _varint(len(content)) + content


def _number(number: int, value: int) -> bytes:
    return _tag(number, _VARINT) + _varint(value)


def _tag(number: int, wire: int) -> bytes:
    return _varint(number << 3 | wire)


def _varint(value: int) -> bytes:
    value &= (1 << 64) - 1
    pieces = bytearray()
    while value > 0x7F:
        pieces.append(value & 0x7F | 0x80)
        value >>= 7
    pieces.append(value)
    return bytes(pieces)
