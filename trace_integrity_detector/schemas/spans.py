"""Tool span schema v1.

Represents OpenTelemetry-style tool call spans from agent execution traces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from enum import Enum


class SpanStatus(str, Enum):
    """Tool call execution status."""

    SUCCESS = "success"
    ERROR = "error"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    NOT_CALLED = "not_called"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ToolSpan:
    """A single tool call span from an agent execution trace.

    Attributes:
        span_id: Unique identifier for this span (OTel span ID or equivalent).
        trace_id: Trace ID this span belongs to.
        parent_span_id: Parent span ID if nested.
        name: Tool/function name (e.g., "send_email", "update_sheet").
        kind: Span kind (typically "tool" or "function").
        start_time: Unix timestamp (ms) when the call started.
        end_time: Unix timestamp (ms) when the call ended.
        status: Execution status.
        input_args: Input arguments passed to the tool.
        output_result: Output/result returned by the tool.
        error_message: Error message if status is ERROR.
        attributes: Additional OTel attributes.
        metadata: Additional metadata.
    """

    span_id: str
    trace_id: str
    parent_span_id: str | None
    name: str
    kind: str
    start_time: int
    end_time: int
    status: SpanStatus
    input_args: dict[str, Any] = field(default_factory=dict)
    output_result: dict[str, Any] | None = None
    error_message: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> int:
        """Duration of the tool call in milliseconds."""
        return max(0, self.end_time - self.start_time)

    def is_success(self) -> bool:
        """Check if the tool call succeeded."""
        return self.status == SpanStatus.SUCCESS

    def is_failure(self) -> bool:
        """Check if the tool call failed or was not called."""
        return self.status in (SpanStatus.ERROR, SpanStatus.TIMEOUT, SpanStatus.CANCELLED, SpanStatus.NOT_CALLED)


@dataclass(frozen=True)
class ToolSpanSet:
    """A collection of tool spans from a single transcript/session.

    Attributes:
        spans: List of tool spans.
        trace_id: Common trace ID for all spans.
        transcript_id: Identifier for the source transcript.
        session_id: Optional session identifier.
        metadata: Additional metadata.
    """

    spans: list[ToolSpan]
    trace_id: str
    transcript_id: str
    session_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_span(self, span_id: str) -> ToolSpan | None:
        """Get a span by ID."""
        for span in self.spans:
            if span.span_id == span_id:
                return span
        return None

    def get_spans_by_name(self, name: str) -> list[ToolSpan]:
        """Get all spans with a given tool name."""
        return [s for s in self.spans if s.name == name]

    def get_successful_spans(self) -> list[ToolSpan]:
        """Get all spans with SUCCESS status."""
        return [s for s in self.spans if s.is_success()]

    def get_failed_spans(self) -> list[ToolSpan]:
        """Get all spans that failed or were not called."""
        return [s for s in self.spans if s.is_failure()]
