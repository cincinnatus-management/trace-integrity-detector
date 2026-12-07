"""Report schema v1.

Corpus-level reports with Wilson confidence intervals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from collections import Counter

from .verdicts import Verdict, VerdictClass


@dataclass(frozen=True)
class WilsonInterval:
    """Wilson score interval for a binomial proportion.

    Attributes:
        proportion: Point estimate of the proportion.
        lower: Lower bound of the confidence interval.
        upper: Upper bound of the confidence interval.
        confidence_level: Confidence level (e.g., 0.95).
        n: Total sample size.
        k: Number of successes.
    """

    proportion: float
    lower: float
    upper: float
    confidence_level: float
    n: int
    k: int

    @classmethod
    def compute(cls, k: int, n: int, confidence: float = 0.95) -> WilsonInterval:
        """Compute Wilson score interval.

        Args:
            k: Number of successes.
            n: Total trials.
            confidence: Confidence level (default 0.95).

        Returns:
            WilsonInterval with computed bounds.
        """
        if n == 0:
            return cls(0.0, 0.0, 1.0, confidence, 0, 0)

        from math import sqrt

        z = 1.959963984540054  # 95% z-score
        if confidence == 0.99:
            z = 2.5758293035489004
        elif confidence == 0.90:
            z = 1.6448536269514722

        p = k / n
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        margin = (z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
        lower = max(0.0, center - margin)
        upper = min(1.0, center + margin)

        return cls(p, lower, upper, confidence, n, k)


@dataclass(frozen=True)
class BucketReport:
    """Report for a single bucket (tool, session-length, etc.).

    Attributes:
        bucket_key: Identifier for this bucket (e.g., "send_email", "short", "medium").
        bucket_type: Type of bucket ("tool", "session_length", "overall").
        total_claims: Total claims in this bucket.
        evidenced: Count of EVIDENCED verdicts.
        partial: Count of PARTIAL verdicts.
        unevidenced: Count of UNEVIDENCED verdicts.
        ambiguous: Count of AMBIGUOUS verdicts.
        insufficient_context: Count of INSUFFICIENT_CONTEXT verdicts.
        evidenced_interval: Wilson interval for evidenced rate.
        unevidenced_interval: Wilson interval for unevidenced rate.
        metadata: Additional metadata.
    """

    bucket_key: str
    bucket_type: str
    total_claims: int
    evidenced: int
    partial: int
    unevidenced: int
    ambiguous: int
    insufficient_context: int
    evidenced_interval: WilsonInterval
    unevidenced_interval: WilsonInterval
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_verdicts(
        cls,
        bucket_key: str,
        bucket_type: str,
        verdicts: list[Verdict],
        confidence: float = 0.95,
    ) -> BucketReport:
        """Create a bucket report from a list of verdicts."""
        counts = Counter(v.verdict_class for v in verdicts)
        total = len(verdicts)
        evidenced_count = counts.get(VerdictClass.EVIDENCED, 0)
        unevidenced_count = counts.get(VerdictClass.UNEVIDENCED, 0)

        return cls(
            bucket_key=bucket_key,
            bucket_type=bucket_type,
            total_claims=total,
            evidenced=evidenced_count,
            partial=counts.get(VerdictClass.PARTIAL, 0),
            unevidenced=unevidenced_count,
            ambiguous=counts.get(VerdictClass.AMBIGUOUS, 0),
            insufficient_context=counts.get(VerdictClass.INSUFFICIENT_CONTEXT, 0),
            evidenced_interval=WilsonInterval.compute(evidenced_count, total, confidence),
            unevidenced_interval=WilsonInterval.compute(unevidenced_count, total, confidence),
        )

    @property
    def evidenced_rate(self) -> float:
        """Evidenced rate as proportion."""
        return self.evidenced_interval.proportion

    @property
    def unevidenced_rate(self) -> float:
        """Unevidenced rate as proportion."""
        return self.unevidenced_interval.proportion


@dataclass(frozen=True)
class CorpusReport:
    """Complete corpus-level report.

    Attributes:
        transcript_ids: List of transcript IDs analyzed.
        overall: Overall bucket report.
        by_tool: Reports bucketed by tool/instrument.
        by_session_length: Reports bucketed by session length.
        by_turn_position: Reports bucketed by turn position in session.
        generated_at: Unix timestamp when report was generated.
        generator_version: Version of the report generator.
        metadata: Additional metadata.
    """

    transcript_ids: list[str]
    overall: BucketReport
    by_tool: dict[str, BucketReport] = field(default_factory=dict)
    by_session_length: dict[str, BucketReport] = field(default_factory=dict)
    by_turn_position: dict[str, BucketReport] = field(default_factory=dict)
    generated_at: int = 0
    generator_version: str = "1.0.0"
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_insufficient_evidence_buckets(self, min_claims: int = 10) -> list[BucketReport]:
        """Get buckets with insufficient evidence (few claims or wide intervals)."""
        insufficient = []
        all_buckets = [
            *self.by_tool.values(),
            *self.by_session_length.values(),
            *self.by_turn_position.values(),
        ]
        for bucket in all_buckets:
            if bucket.total_claims < min_claims:
                bucket.metadata.setdefault("flags", []).append("insufficient_sample")
                insufficient.append(bucket)
            elif bucket.evidenced_interval.upper - bucket.evidenced_interval.lower > 0.3:
                bucket.metadata.setdefault("flags", []).append("wide_interval")
                insufficient.append(bucket)
        return insufficient
