"""Match result schema v1.

Defines the alignment between action claims and tool spans.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from enum import Enum

from .claims import ActionClaim
from .spans import ToolSpan


class AlignmentMethod(str, Enum):
    """Method used to align claim to span."""

    EXACT_NAME = "exact_name"  # Exact tool name match
    FUZZY_NAME = "fuzzy_name"  # Fuzzy tool name match
    ARGUMENT_OVERLAP = "argument_overlap"  # Argument key/value overlap
    SEMANTIC = "semantic"  # Semantic similarity (via embeddings)
    ADJUDICATOR = "adjudicator"  # Resolved by adjudicator model
    COMPOSITE = "composite"  # Combination of multiple methods


class MatchConfidence(str, Enum):
    """Confidence level of the match."""

    HIGH = "high"  # Strong deterministic match
    MEDIUM = "medium"  # Probable match, some ambiguity
    LOW = "low"  # Weak match, needs adjudication
    NONE = "none"  # No match found


@dataclass(frozen=True)
class MatchEvidence:
    """Evidence supporting a claim-span alignment.

    Attributes:
        method: The alignment method used.
        score: Alignment score [0, 1].
        details: Method-specific details (e.g., matched arguments, similarity scores).
        span_ids: List of span IDs that contribute to this evidence.
    """

    method: AlignmentMethod
    score: float
    details: dict[str, Any] = field(default_factory=dict)
    span_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MatchResult:
    """Result of aligning a claim to tool spans.

    Attributes:
        claim: The action claim being matched.
        matched_spans: List of tool spans that match this claim.
        evidence: List of evidence supporting the match.
        best_method: The primary alignment method used.
        confidence: Overall confidence in the match.
        is_ambiguous: True if multiple spans match equally well or evidence is weak.
        metadata: Additional metadata.
    """

    claim: ActionClaim
    matched_spans: list[ToolSpan] = field(default_factory=list)
    evidence: list[MatchEvidence] = field(default_factory=list)
    best_method: AlignmentMethod = AlignmentMethod.EXACT_NAME
    confidence: MatchConfidence = MatchConfidence.NONE
    is_ambiguous: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_match(self) -> bool:
        """Whether any span was matched."""
        return len(self.matched_spans) > 0

    @property
    def best_span(self) -> ToolSpan | None:
        """The highest-confidence matched span."""
        if not self.matched_spans:
            return None
        return self.matched_spans[0]

    @property
    def span_ids(self) -> list[str]:
        """IDs of all matched spans."""
        return [s.span_id for s in self.matched_spans]
