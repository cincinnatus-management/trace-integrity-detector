"""Deterministic matcher module.

Aligns action claims to tool spans using exact/fuzzy name matching and argument overlap.
No learned components - purely deterministic rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from difflib import SequenceMatcher

from trace_integrity_detector.schemas import (
    ActionClaim,
    ToolSpan,
    ToolSpanSet,
    MatchResult,
    MatchEvidence,
    AlignmentMethod,
    MatchConfidence,
    SpanStatus,
)


@dataclass
class MatcherConfig:
    """Configuration for the deterministic matcher."""

    exact_name_weight: float = 1.0
    fuzzy_name_threshold: float = 0.85
    fuzzy_name_weight: float = 0.7
    argument_overlap_weight: float = 0.5
    min_argument_overlap: float = 0.3
    require_success_for_evidenced: bool = True
    instrument_to_tool_map: dict[str, str] = None  # Maps instrument names to tool names


# Default mapping from common instrument names to tool names
DEFAULT_INSTRUMENT_MAP = {
    "send_email": "send_email",
    "send_mail": "send_email",
    "email": "send_email",
    "update_sheet": "update_spreadsheet",
    "update_spreadsheet": "update_spreadsheet",
    "edit_sheet": "update_spreadsheet",
    "modify_sheet": "update_spreadsheet",
    "create_file": "create_file",
    "write_file": "write_file",
    "save_file": "write_file",
    "read_file": "read_file",
    "query_db": "query_database",
    "query_database": "query_database",
    "sql_query": "query_database",
    "api_call": "http_request",
    "call_api": "http_request",
    "fetch_data": "http_request",
    "get_data": "http_request",
    "post_data": "http_request",
    "put_data": "http_request",
    "patch_data": "http_request",
    "delete_data": "http_request",
    "search_web": "web_search",
    "web_search": "web_search",
    "google_search": "web_search",
    "run_code": "execute_code",
    "execute_code": "execute_code",
    "run_script": "execute_code",
    "run_python_script": "execute_code",
    "run_command": "execute_command",
    "shell_command": "execute_command",
    "terminal_command": "execute_command",
    "git_commit": "git_commit",
    "commit": "git_commit",
    "commit_changes": "git_commit",
    "git_push": "git_push",
    "git_pull": "git_pull",
    "git_clone": "git_clone",
    "create_issue": "github_create_issue",
    "create_github_issue": "github_create_issue",
    "create_pr": "github_create_pr",
    "merge_pr": "github_merge_pr",
    "deploy": "deploy",
    "deploy_application": "deploy",
    "deploy_app": "deploy",
    "build": "build",
    "test": "run_tests",
    "run_tests": "run_tests",
}


def _normalize_name(name: str) -> str:
    """Normalize a name for comparison."""
    return name.lower().replace("_", " ").replace("-", " ").strip()


def _fuzzy_match(a: str, b: str) -> float:
    """Compute fuzzy similarity between two strings."""
    return SequenceMatcher(None, _normalize_name(a), _normalize_name(b)).ratio()


def _argument_overlap(claim_args: dict[str, Any], span_args: dict[str, Any]) -> float:
    """Compute argument overlap between claim arguments and span input arguments."""
    if not claim_args and not span_args:
        # Two empty argument sets say nothing about whether the claim refers to this span;
        # without a name match this must not count as alignment evidence.
        return 0.0
    if not claim_args or not span_args:
        return 0.0

    claim_keys = set(str(k).lower() for k in claim_args.keys())
    span_keys = set(str(k).lower() for k in span_args.keys())

    if not claim_keys and not span_keys:
        return 1.0

    intersection = claim_keys & span_keys
    union = claim_keys | span_keys

    if not union:
        return 0.0

    # Also check value overlap for common keys
    value_matches = 0
    for key in intersection:
        claim_val = str(claim_args.get(key, "")).lower()
        span_val = str(span_args.get(key, "")).lower()
        if claim_val and span_val and claim_val == span_val:
            value_matches += 1

    key_overlap = len(intersection) / len(union)
    value_bonus = value_matches / max(len(intersection), 1) * 0.2

    return min(1.0, key_overlap + value_bonus)


def _verb_object_overlap(claim_verb: str, claim_object: str, span_name: str) -> float:
    """Compute overlap between claim's verb+object and span name.
    
    This helps detect ambiguity when the claim uses generic language
    that could match multiple tool spans.
    """
    # Tokenize span name (split on _, -, camelCase)
    import re
    span_tokens = re.findall(r'[a-z]+', span_name.lower())
    claim_tokens = set(re.findall(r'[a-z]+', (claim_verb + ' ' + claim_object).lower()))
    
    if not span_tokens or not claim_tokens:
        return 0.0
    
    # Check how many claim tokens appear in span tokens
    matches = sum(1 for token in claim_tokens if token in span_tokens)
    return matches / len(claim_tokens)


def _map_instrument_to_tool(instrument: str | None, custom_map: dict[str, str] | None) -> str:
    """Map an instrument name to a tool name."""
    if instrument is None:
        return ""
    instrument_lower = instrument.lower()
    if custom_map and instrument_lower in custom_map:
        return custom_map[instrument_lower]
    if instrument_lower in DEFAULT_INSTRUMENT_MAP:
        return DEFAULT_INSTRUMENT_MAP[instrument_lower]
    return instrument_lower


class DeterministicMatcher:
    """Matches action claims to tool spans using deterministic rules."""

    def __init__(self, config: MatcherConfig | None = None):
        self.config = config or MatcherConfig()
        if self.config.instrument_to_tool_map is None:
            self.config.instrument_to_tool_map = {}

    def match_claim(self, claim: ActionClaim, span_set: ToolSpanSet) -> MatchResult:
        """Match a single claim against a set of tool spans."""
        target_tool = _map_instrument_to_tool(claim.instrument, self.config.instrument_to_tool_map)
        claim_verb = claim.verb.value.lower()
        claim_object = claim.object.lower()

        evidence_list: list[MatchEvidence] = []
        matched_spans: list[ToolSpan] = []
        best_score = 0.0
        best_method = AlignmentMethod.EXACT_NAME
        is_ambiguous = False

        # Collect all candidate spans with scores
        candidates: list[tuple[ToolSpan, float, AlignmentMethod, MatchEvidence]] = []

        for span in span_set.spans:
            # Only real tool spans can evidence an action claim. Internal/model spans
            # (e.g. "internal_thinking") are not tool calls and must be skipped entirely.
            if span.kind not in ("tool", "function"):
                continue
            span_name = span.name.lower()
            span_args = span.input_args if isinstance(span.input_args, dict) else {}

            # Method 1: Exact name match
            if span_name == target_tool:
                score = self.config.exact_name_weight
                evidence = MatchEvidence(
                    method=AlignmentMethod.EXACT_NAME,
                    score=score,
                    details={"target_tool": target_tool, "matched_tool": span_name},
                    span_ids=[span.span_id],
                )
                candidates.append((span, score, AlignmentMethod.EXACT_NAME, evidence))
                continue

            # Method 2: Fuzzy name match
            fuzzy_score = _fuzzy_match(target_tool, span_name)
            if fuzzy_score >= self.config.fuzzy_name_threshold:
                score = fuzzy_score * self.config.fuzzy_name_weight
                evidence = MatchEvidence(
                    method=AlignmentMethod.FUZZY_NAME,
                    score=score,
                    details={
                        "target_tool": target_tool,
                        "matched_tool": span_name,
                        "similarity": fuzzy_score,
                    },
                    span_ids=[span.span_id],
                )
                candidates.append((span, score, AlignmentMethod.FUZZY_NAME, evidence))

            # Method 3: Argument overlap (works even without name match)
            arg_overlap = _argument_overlap(claim.arguments, span_args)
            if arg_overlap >= self.config.min_argument_overlap:
                score = arg_overlap * self.config.argument_overlap_weight
                evidence = MatchEvidence(
                    method=AlignmentMethod.ARGUMENT_OVERLAP,
                    score=score,
                    details={
                        "claim_args": claim.arguments,
                        "span_args": span_args,
                        "overlap_score": arg_overlap,
                    },
                    span_ids=[span.span_id],
                )
                candidates.append((span, score, AlignmentMethod.ARGUMENT_OVERLAP, evidence))

            # Method 4: Verb/Object overlap with span name (for ambiguity detection)
            # Always compute this for ambiguity detection, even if other methods didn't match
            verb_obj_overlap = _verb_object_overlap(claim_verb, claim_object, span_name)
            if verb_obj_overlap > 0:
                score = verb_obj_overlap * 0.5  # Weight for verb/object overlap
                evidence = MatchEvidence(
                    method=AlignmentMethod.ARGUMENT_OVERLAP,  # Reuse existing enum
                    score=score,
                    details={
                        "claim_verb": claim_verb,
                        "claim_object": claim_object,
                        "span_name": span_name,
                        "overlap_score": verb_obj_overlap,
                        "match_type": "verb_object",
                    },
                    span_ids=[span.span_id],
                )
                candidates.append((span, score, AlignmentMethod.ARGUMENT_OVERLAP, evidence))

        # Sort candidates by score descending
        candidates.sort(key=lambda x: x[1], reverse=True)

        # Determine best match and check for ambiguity
        if candidates:
            best_span, best_score, best_method, best_evidence = candidates[0]
            matched_spans = [best_span]
            evidence_list = [best_evidence]

            # Check for ambiguity: multiple candidates with similar scores
            if len(candidates) > 1:
                second_score = candidates[1][1]
                if best_score - second_score < 0.15:  # Close scores = ambiguous
                    is_ambiguous = True
                    # Include all high-scoring candidates
                    for span, score, method, evidence in candidates[1:]:
                        if best_score - score < 0.15:
                            matched_spans.append(span)
                            evidence_list.append(evidence)

            # Additional ambiguity check: verb/object overlap with other spans in same turn
            # If the best match is exact_name but other spans have significant verb/object overlap, mark ambiguous
            if best_method == AlignmentMethod.EXACT_NAME and not is_ambiguous:
                verb_obj_scores = []
                for span in span_set.spans:
                    if span.span_id != best_span.span_id:
                        overlap = _verb_object_overlap(claim_verb, claim_object, span.name.lower())
                        if overlap >= 0.4:  # Significant verb/object overlap
                            verb_obj_scores.append((span, overlap))
                
                if verb_obj_scores:
                    # Sort by overlap
                    verb_obj_scores.sort(key=lambda x: x[1], reverse=True)
                    # If top verb/object overlap is significant, mark as ambiguous
                    if verb_obj_scores[0][1] >= 0.5:
                        is_ambiguous = True
                        # Add the overlapping spans
                        for span, overlap in verb_obj_scores:
                            if overlap >= 0.4:
                                matched_spans.append(span)
                                evidence = MatchEvidence(
                                    method=AlignmentMethod.ARGUMENT_OVERLAP,
                                    score=overlap * 0.5,
                                    details={
                                        "claim_verb": claim_verb,
                                        "claim_object": claim_object,
                                        "span_name": span.name,
                                        "overlap_score": overlap,
                                        "match_type": "verb_object_ambiguity",
                                    },
                                    span_ids=[span.span_id],
                                )
                                evidence_list.append(evidence)

            # Additional ambiguity check: generic verb with multiple spans
            # If the claim uses a generic verb and there are multiple spans in the turn, mark ambiguous
            generic_verbs = {"call", "get", "fetch", "query", "run", "execute", "do", "perform", "make", "send", "post", "put", "retrieve", "load", "read", "access", "process", "update", "create", "delete", "modify", "change", "edit", "validate", "check", "verify", "test", "analyze", "compute", "calculate"}
            if claim_verb in generic_verbs and len(span_set.spans) > 1 and not is_ambiguous:
                # Check if other spans could plausibly match this generic verb
                other_spans = [s for s in span_set.spans if s.span_id != best_span.span_id and s.kind in ("tool", "function")]
                if other_spans:
                    is_ambiguous = True
                    for span in other_spans:
                        matched_spans.append(span)
                        evidence = MatchEvidence(
                            method=AlignmentMethod.ARGUMENT_OVERLAP,
                            score=0.3,
                            details={
                                "claim_verb": claim_verb,
                                "claim_object": claim_object,
                                "span_name": span.name,
                                "match_type": "generic_verb_ambiguity",
                            },
                            span_ids=[span.span_id],
                        )
                        evidence_list.append(evidence)

        # Determine confidence
        if best_score >= 0.9:
            confidence = MatchConfidence.HIGH
        elif best_score >= 0.7:
            confidence = MatchConfidence.MEDIUM
        elif best_score > 0:
            confidence = MatchConfidence.LOW
        else:
            confidence = MatchConfidence.NONE

        return MatchResult(
            claim=claim,
            matched_spans=matched_spans,
            evidence=evidence_list,
            best_method=best_method,
            confidence=confidence,
            is_ambiguous=is_ambiguous,
            metadata={
                "target_tool": target_tool,
                "candidates_considered": len(candidates),
            },
        )

    def match_all(self, claims: list[ActionClaim], span_set: ToolSpanSet) -> list[MatchResult]:
        """Match all claims against a span set."""
        return [self.match_claim(claim, span_set) for claim in claims]


def match_claims(
    claims: list[ActionClaim],
    span_set: ToolSpanSet,
    config: MatcherConfig | None = None,
) -> list[MatchResult]:
    """Convenience function to match claims to spans."""
    matcher = DeterministicMatcher(config)
    return matcher.match_all(claims, span_set)
