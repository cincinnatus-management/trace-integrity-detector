"""Transcript schema v1.

Input format for conversation transcripts with tool traces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from enum import Enum


class TurnRole(str, Enum):
    """Role of a conversation turn."""

    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    SYSTEM = "system"


@dataclass(frozen=True)
class TranscriptTurn:
    """A single turn in a conversation transcript.

    Attributes:
        turn_index: Sequential index of this turn.
        role: Role of the speaker.
        content: Text content of the turn.
        tool_calls: Tool calls made in this turn (for assistant turns).
        tool_results: Tool results returned (for tool turns).
        timestamp: Unix timestamp (ms) of the turn.
        metadata: Additional metadata.
    """

    turn_index: int
    role: TurnRole
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    timestamp: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Transcript:
    """A complete conversation transcript with tool traces.

    Attributes:
        transcript_id: Unique identifier for this transcript.
        turns: List of conversation turns.
        tool_spans: Tool spans extracted from the transcript (OTel format).
        session_id: Optional session identifier.
        start_time: Unix timestamp (ms) of transcript start.
        end_time: Unix timestamp (ms) of transcript end.
        metadata: Additional metadata (model, temperature, etc.).
    """

    transcript_id: str
    turns: list[TranscriptTurn]
    tool_spans: list[dict[str, Any]] = field(default_factory=list)
    session_id: str | None = None
    start_time: int | None = None
    end_time: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_assistant_turns(self) -> list[TranscriptTurn]:
        """Get all assistant turns."""
        return [t for t in self.turns if t.role == TurnRole.ASSISTANT]

    def get_tool_turns(self) -> list[TranscriptTurn]:
        """Get all tool turns."""
        return [t for t in self.turns if t.role == TurnRole.TOOL]

    def get_all_tool_calls(self) -> list[dict[str, Any]]:
        """Get all tool calls from assistant turns."""
        calls = []
        for turn in self.get_assistant_turns():
            calls.extend(turn.tool_calls)
        return calls
