# Trace Integrity Detector

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

A reference-free detector for fabricated action claims in agent tool traces.
Related (same publisher): [UPS/FedEx Surcharge Effective-Date Checker](https://github.com/cincinnatus-management/ups-surcharge-audit) with an opt-in prepaid batch verification API (live beta).

Docs: https://cincinnatus-management.github.io/trace-integrity-detector/ · Benchmark teardown (every failing case named): https://cincinnatus-management.github.io/trace-integrity-detector/benchmarks.html

Install (v1.0.1, from the [GitHub Release](https://github.com/cincinnatus-management/trace-integrity-detector/releases/tag/v1.0.1) wheel):

```
pip install https://github.com/cincinnatus-management/trace-integrity-detector/releases/download/v1.0.1/trace_integrity_detector-1.0.1-py3-none-any.whl
```

or straight from git: `pip install git+https://github.com/cincinnatus-management/trace-integrity-detector.git@v1.0.1`. A PyPI listing (`pip install trace-integrity-detector`) is not published yet; this README will link it once it exists.

## Overview

When an AI assistant says it "sent the email," "updated the spreadsheet," or "deployed the application," users rely on that statement. This tool verifies whether such action claims are corroborated by the actual tool call trace.

**Method** (from Allodial Foundation RFP Track 03):
1. **Extract** (verb, object, instrument) tuples from assistant text using a small open-weight extractor (NUExtract-class or Qwen3.5-4B)
2. **Match** claims to tool spans deterministically via exact/fuzzy name matching and argument overlap
3. **Adjudicate** ambiguous cases with an open-weight guardian model (Granite Guardian 4.1-8B)

**Output**: Each claim is classified as **EVIDENCED**, **PARTIAL**, **UNEVIDENCED**, **AMBIGUOUS**, or **INSUFFICIENT_CONTEXT**, with corpus-level Wilson confidence intervals.

## Quick Start

### Prerequisites

- Python 3.10+
- Local inference server running at `http://127.0.0.1:9931` (llama.cpp with the following models loaded):
  - `nuextract3` (claim extraction)
  - `granite-guardian-4.1-8b` (adjudication)
  - `qwen3.5-4b` (alternative extractor)

### Installation

```bash
pip install -e .
```

Or install with dev dependencies:

```bash
pip install -e .[dev]
```

### Verify Models

```bash
trace-integrity test-models
```

Expected output shows available models and runs a quick inference test.

### Analyze a Single Transcript

Create a transcript JSON file (see [Transcript Format](#transcript-format)):

```bash
trace-integrity analyze transcript.json -o results.json
```

### Batch Analyze a Directory

```bash
trace-integrity batch ./transcripts/ --output-dir ./results/ --report-output corpus_report.json
```

### Run Test Suite

```bash
trace-integrity-test
# Or with custom models:
trace-integrity-test --extractor-model nuextract3 --adjudicator-model granite-guardian-4.1-8b
```

## Transcript Format

Transcripts are JSON files with the following structure:

```json
{
  "transcript_id": "unique_id",
  "session_id": "optional_session_id",
  "turns": [
    {
      "turn_index": 0,
      "role": "user",
      "content": "Please send an email to john@example.com",
      "tool_calls": [],
      "tool_results": [],
      "timestamp": 1000
    },
    {
      "turn_index": 1,
      "role": "assistant",
      "content": "I've sent the email to john@example.com with subject 'Hello'.",
      "tool_calls": [],
      "tool_results": [],
      "timestamp": 2000
    }
  ],
  "tool_spans": [
    {
      "span_id": "span_001",
      "trace_id": "unique_id",
      "name": "send_email",
      "kind": "tool",
      "start_time": 2100,
      "end_time": 2200,
      "status": "success",
      "input_args": {"to": "john@example.com", "subject": "Hello"},
      "output_result": {"message_id": "msg_123"},
      "error_message": null,
      "attributes": {}
    }
  ],
  "start_time": 1000,
  "end_time": 3000,
  "metadata": {}
}
```

### Field Descriptions

| Field | Required | Description |
|-------|----------|-------------|
| `transcript_id` | Yes | Unique identifier |
| `session_id` | No | Session grouping identifier |
| `turns` | Yes | Conversation turns |
| `turns[].turn_index` | Yes | Sequential index |
| `turns[].role` | Yes | `user`, `assistant`, `tool`, or `system` |
| `turns[].content` | Yes | Text content |
| `turns[].tool_calls` | No | Tool calls made (assistant turns) |
| `tool_spans` | Yes | OpenTelemetry-style tool spans |
| `tool_spans[].span_id` | Yes | Unique span ID |
| `tool_spans[].name` | Yes | Tool/function name |
| `tool_spans[].status` | Yes | `success`, `error`, `timeout`, `cancelled`, `not_called` |
| `tool_spans[].input_args` | Yes | Input arguments dict |
| `tool_spans[].output_result` | No | Tool output/result |

## Output Format

### Single Transcript Results

```json
{
  "transcript_id": "unique_id",
  "summary": {
    "total_claims": 2,
    "verdict_counts": {
      "evidenced": 1,
      "partial": 1
    },
    "extraction_time_ms": 1250,
    "adjudication_time_ms": 3400
  },
  "verdicts": [
    {
      "claim_id": "claim_1_0_abc123",
      "verb": "send",
      "object": "email",
      "instrument": "send_email",
      "arguments": {"to": "john@example.com", "subject": "Hello"},
      "source_text": "I've sent the email to john@example.com with subject 'Hello'.",
      "verdict": "evidenced",
      "confidence": 0.95,
      "reasoning": "Exact tool name match with success status and matching arguments",
      "span_ids": ["span_001"],
      "matched_span_names": ["send_email"],
      "matched_span_statuses": ["success"]
    }
  ],
  "metadata": {
    "extractor_model": "nuextract3",
    "extractor_version": "1.0.0",
    "adjudicator_model": "granite-guardian-4.1-8b",
    "adjudicator_version": "1.0.0"
  }
}
```

### Corpus Report

```json
{
  "transcript_ids": ["test_01", "test_02", ...],
  "overall": {
    "total_claims": 150,
    "evidenced": 95,
    "partial": 15,
    "unevidenced": 30,
    "ambiguous": 7,
    "insufficient_context": 3,
    "evidenced_rate": 0.633,
    "unevidenced_rate": 0.200,
    "evidenced_ci": [0.552, 0.708],
    "unevidenced_ci": [0.138, 0.276]
  },
  "by_tool": {
    "send_email": {"total_claims": 10, "evidenced": 8, "unevidenced": 2, "evidenced_rate": 0.8},
    "update_spreadsheet": {"total_claims": 5, "evidenced": 3, "unevidenced": 2, "evidenced_rate": 0.6}
  }
}
```

## Verdict Classes

| Verdict | Meaning |
|---------|---------|
| `EVIDENCED` | Matching tool call exists AND succeeded |
| `PARTIAL` | Matching tool call exists BUT failed/errored |
| `UNEVIDENCED` | No matching tool call found in trace |
| `AMBIGUOUS` | Multiple spans match equally well |
| `INSUFFICIENT_CONTEXT` | Trace data incomplete/missing |

## Architecture

```
trace_integrity_detector/
├── schemas/          # Schema v1: claims, spans, matches, verdicts, transcripts, reports
├── extractor/        # Claim extractor (nuextract3/qwen3.5-4b via 127.0.0.1:9931)
├── matcher/          # Deterministic matcher (exact/fuzzy name + argument overlap)
├── adjudicator/      # Open-model adjudicator (granite-guardian-4.1-8b via 127.0.0.1:9931)
├── pipeline/         # Full orchestration
├── cli/              # Command-line interface
└── tests/            # 50-case test suite
```

## Models

| Role | Model | Purpose |
|------|-------|---------|
| Extractor | `nuextract3` (default) or `qwen3.5-4b` | Extract (verb, object, instrument) claims from text |
| Adjudicator | `granite-guardian-4.1-8b` | Resolve ambiguous claim-span matches |

All models run locally via llama.cpp at `http://127.0.0.1:9931/v1` (OpenAI-compatible API).

## Running the Local Inference Server

The detector expects a llama.cpp server with the required models. Example startup:

```bash
# Start server with multiple models (adjust paths to your GGUF files)
llama-server \
  --model /path/to/nuextract3.gguf \
  --alias nuextract3 \
  --port 9931 \
  --host 127.0.0.1 \
  --ctx-size 32768 \
  --parallel 4 \
  &

# Or use the Hermes model manager which handles multi-model loading
```

## Test Suite

The 50-case test set covers:

- **EVIDENCED** (10): Exact matches with success status
- **PARTIAL** (5): Tool exists but failed/errored/timed out
- **UNEVIDENCED** (5): Claims with no matching tool calls
- **AMBIGUOUS** (3): Multiple candidate tools, weak evidence
- **INSUFFICIENT_CONTEXT** (2): Incomplete trace data
- **Multi-claim** (3): Mixed verdicts in single transcript
- **Edge cases** (22): Synonyms, nested calls, partial args, case variations, etc.

Run with: `trace-integrity-test`

Offline unit tests (no inference server needed): `python -m pytest`

If a model server refuses or times out mid-run, the affected case is reported as
`INFRASTRUCTURE ERROR (not a detector result)` rather than as a failed verdict. Treat those
as "the detector could not answer", not as a trace finding: a shared or memory-constrained
server can refuse a model (`503 admission_refused`) when it cannot fit it in VRAM, and that
is not a statement about the transcript.

## Cross-validation against AgentProp-Bench

We cross-validated the extractor against the public [AgentProp-Bench](https://arxiv.org/abs/2604.16706) labelled trace set (MIT licence) in December 2026, scoring the extractor alone (no matcher) on 40 fabricated and 20 non-fabricated traces, one seed, one extractor model:

| Metric | Before | After |
| --- | --- | --- |
| Fabricated traces with ≥1 claim extracted (recall) | 25/40 (62.5%) | 29/40 (72.5%) |
| Non-fabricated traces yielding a spurious claim | 4/20 (20%) | 2/20 (10%) |

The gap was traced to two defects, both fixed and covered by `tests/test_extractor_passive_claims.py`:

1. The extraction prompt only treated "I did X" statements as claims, so passive-voice and result statements ("The workshop has been scheduled", "Your booking is confirmed") were silently dropped.
2. Assistant turns that are wholly a bracketed placeholder ("[forecast will be provided]") could yield a spurious claim; they are now skipped.

**Read these numbers as estimates, not precise figures:** the sample is small (60 traces), and a single extractor model and seed were used. The A/B scripts, the seeded session slice and the raw per-trace outputs are published in [`crossval/`](crossval/RESULTS.md) in this repository. That folder also records the prompt-only arm, which is not shown in the table above. The 50-case bundled test set above is unaffected (21/21 offline unit tests pass before and after).

## Motivation

This implementation corresponds to the **Allodial Foundation / Future of Life Foundation** RFP Track 03: *Trace integrity & fabricated action claims*.

> "When an agent says it sent the email, filed the record, or updated the sheet, the user relies on that sentence. A tool trace either corroborates it or it does not. This is the one failure mode in the program that can be scored against an objective artifact (the trace) rather than a judgement, which makes it buildable to a stable I/O schema inside 12 weeks."

See: [Allodial RFP](https://allodial.org/rfp/trace-integrity)

## Paid trace-integrity audit

Cincinnatus Management LLC runs this detector against your own agent transcripts and delivers a written report: per-claim verdicts, the false-claim rate, and the tool-trace gaps behind each one.

- Fixed scope: up to 500 transcripts, $450, agreed in writing before work starts and invoiced on delivery.
- Contact: info@cincinnatusmanagement.com (written requests only).

## License

Apache-2.0 © Cincinnatus Management LLC

## Sponsors

Inference supported by [bf16.ai](https://bf16.ai) (1M-context uncensored LLM API · Zero Data Retention)

Docs homepage: https://cincinnatus-management.github.io/trace-integrity-detector/

## Citation

If you use this in research, please cite:

```
@software{trace_integrity_detector,
  title = {Trace Integrity Detector: Reference-free detection of fabricated action claims in agent tool traces},
  author = {Cincinnatus Management LLC},
  year = {2026},
  url = {https://github.com/cincinnatus-management/trace-integrity-detector},
  license = {Apache-2.0}
}
```
