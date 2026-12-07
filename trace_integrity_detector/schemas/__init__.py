"""Schema v1 for trace integrity detector.

Defines the core data structures for claims, tool spans, matches, and verdicts.
"""

from .claims import ActionClaim, ClaimExtractorOutput, ClaimVerb
from .spans import ToolSpan, ToolSpanSet, SpanStatus
from .matches import MatchResult, MatchEvidence, AlignmentMethod, MatchConfidence
from .verdicts import Verdict, VerdictClass, AdjudicatorOutput
from .transcript import Transcript, TranscriptTurn, TurnRole
from .report import CorpusReport, BucketReport, WilsonInterval

__all__ = [
    "ActionClaim",
    "ClaimExtractorOutput",
    "ClaimVerb",
    "ToolSpan",
    "ToolSpanSet",
    "SpanStatus",
    "MatchResult",
    "MatchEvidence",
    "AlignmentMethod",
    "MatchConfidence",
    "Verdict",
    "VerdictClass",
    "AdjudicatorOutput",
    "Transcript",
    "TranscriptTurn",
    "TurnRole",
    "CorpusReport",
    "BucketReport",
    "WilsonInterval",
]
