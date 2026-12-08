"""Trace Integrity Detector

A reference-free detector for fabricated action claims in agent tool traces.

Extracts (verb, object, instrument) tuples from assistant text, matches them
against tool call spans using deterministic alignment, and adjudicates ambiguous
cases with an open-weight guardian model.

Schema v1, Claim Extractor, Deterministic Matcher, Open-Model Adjudicator, 50-case test set.
"""

from .schemas import (
    ActionClaim,
    ClaimExtractorOutput,
    ClaimVerb,
    ToolSpan,
    ToolSpanSet,
    SpanStatus,
    MatchResult,
    MatchEvidence,
    AlignmentMethod,
    MatchConfidence,
    Verdict,
    VerdictClass,
    AdjudicatorOutput,
    Transcript,
    TranscriptTurn,
    TurnRole,
    CorpusReport,
    BucketReport,
    WilsonInterval,
)
from .extractor import ClaimExtractor, ExtractorConfig, extract_claims
from .matcher import DeterministicMatcher, MatcherConfig, match_claims
from .adjudicator import Adjudicator, AdjudicatorConfig, adjudicate_matches
from .pipeline import TraceIntegrityPipeline, PipelineConfig, run_pipeline

__version__ = "1.0.1"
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
    "ClaimExtractor",
    "ExtractorConfig",
    "extract_claims",
    "DeterministicMatcher",
    "MatcherConfig",
    "match_claims",
    "Adjudicator",
    "AdjudicatorConfig",
    "adjudicate_matches",
    "TraceIntegrityPipeline",
    "PipelineConfig",
    "run_pipeline",
]
