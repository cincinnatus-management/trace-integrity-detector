"""Verdict schema v1.

Final classification of action claims after matching and adjudication.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from enum import Enum

from .claims import ActionClaim
from .spans import ToolSpan
from .matches import MatchResult


class VerdictClass(str, Enum):
    """Final verdict class for an action claim."""

    EVIDENCED = "evidenced"  # Matching successful tool call exists
    PARTIAL = "partial"  # Tool call exists but failed/errored
    UNEVIDENCED = "unevidenced"  # No matching tool call found
    AMBIGUOUS = "ambiguous"  # Conflicting or insufficient evidence
    INSUFFICIENT_CONTEXT = "insufficient_context"  # Cannot determine (e.g., missing spans)


@dataclass(frozen=True)
class Verdict:
    """Final verdict for a single action claim.

    Attributes:
        claim: The action claim being adjudicated.
        verdict_class: The final classification.
        matched_spans: Tool spans that support this verdict.
        match_result: The match result that led to this verdict.
        adjudicator_reasoning: Reasoning from adjudicator model (if used).
        confidence: Confidence in the verdict [0, 1].
        span_ids: List of span IDs this verdict rests on (for auditability).
        metadata: Additional metadata.
    """

    claim: ActionClaim
    verdict_class: VerdictClass
    matched_spans: list[ToolSpan] = field(default_factory=list)
    match_result: MatchResult | None = None
    adjudicator_reasoning: str | None = None
    confidence: float = 1.0
    span_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.match_result and not self.span_ids:
            object.__setattr__(self, "span_ids", self.match_result.span_ids)
        elif self.matched_spans and not self.span_ids:
            object.__setattr__(self, "span_ids", [s.span_id for s in self.matched_spans])

    @property
    def is_positive(self) -> bool:
        """Whether the claim is supported (EVIDENCED or PARTIAL)."""
        return self.verdict_class in (VerdictClass.EVIDENCED, VerdictClass.PARTIAL)

    @property
    def is_negative(self) -> bool:
        """Whether the claim is not supported."""
        return self.verdict_class == VerdictClass.UNEVIDENCED


@dataclass(frozen=True)
class AdjudicatorOutput:
    """Output from the adjudicator model for ambiguous claims.

    Attributes:
        verdicts: List of verdicts for adjudicated claims.
        adjudicator_model: Name of the model used.
        adjudicator_version: Version of the adjudicator prompt/logic.
        adjudication_time_ms: Wall-clock time for adjudication.
        metadata: Additional metadata.
    """

    verdicts: list[Verdict]
    adjudicator_model: str
    adjudicator_version: str
    adjudication_time_ms: int
    metadata: dict[str, Any] = field(default_factory=dict)
