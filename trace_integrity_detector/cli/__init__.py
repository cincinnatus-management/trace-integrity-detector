"""Command-line interface for trace integrity detector."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from trace_integrity_detector.schemas import (
    Transcript,
    TranscriptTurn,
    TurnRole,
    VerdictClass,
    CorpusReport,
)
from trace_integrity_detector.pipeline import TraceIntegrityPipeline, PipelineConfig, run_pipeline
from trace_integrity_detector.extractor import ExtractorConfig
from trace_integrity_detector.matcher import MatcherConfig
from trace_integrity_detector.adjudicator import AdjudicatorConfig


def load_transcript(path: Path) -> Transcript:
    """Load a transcript from a JSON file."""
    with open(path, "r") as f:
        data = json.load(f)

    turns = []
    for i, turn_data in enumerate(data.get("turns", [])):
        turns.append(
            TranscriptTurn(
                turn_index=turn_data.get("turn_index", i),
                role=TurnRole(turn_data.get("role", "assistant")),
                content=turn_data.get("content", ""),
                tool_calls=turn_data.get("tool_calls", []),
                tool_results=turn_data.get("tool_results", []),
                timestamp=turn_data.get("timestamp"),
                metadata=turn_data.get("metadata", {}),
            )
        )

    return Transcript(
        transcript_id=data.get("transcript_id", path.stem),
        turns=turns,
        tool_spans=data.get("tool_spans", []),
        session_id=data.get("session_id"),
        start_time=data.get("start_time"),
        end_time=data.get("end_time"),
        metadata=data.get("metadata", {}),
    )


def save_results(
    transcript: Transcript,
    extractor_output: Any,
    match_results: list[Any],
    adjudicator_output: Any,
    output_path: Path,
):
    """Save pipeline results to a JSON file."""
    # Convert verdicts to serializable format
    verdicts_data = []
    for verdict in adjudicator_output.verdicts:
        verdicts_data.append(
            {
                "claim_id": verdict.claim.claim_id,
                "verb": verdict.claim.verb.value,
                "object": verdict.claim.object,
                "instrument": verdict.claim.instrument,
                "arguments": verdict.claim.arguments,
                "source_text": verdict.claim.source_text,
                "verdict": verdict.verdict_class.value,
                "confidence": verdict.confidence,
                "reasoning": verdict.adjudicator_reasoning,
                "span_ids": verdict.span_ids,
                "matched_span_names": [s.name for s in verdict.matched_spans],
                "matched_span_statuses": [s.status.value for s in verdict.matched_spans],
            }
        )

    # Summary counts
    counts = {}
    for v in adjudicator_output.verdicts:
        counts[v.verdict_class.value] = counts.get(v.verdict_class.value, 0) + 1

    output = {
        "transcript_id": transcript.transcript_id,
        "summary": {
            "total_claims": len(extractor_output.claims),
            "verdict_counts": counts,
            "extraction_time_ms": extractor_output.extraction_time_ms,
            "adjudication_time_ms": adjudicator_output.adjudication_time_ms,
        },
        "verdicts": verdicts_data,
        "metadata": {
            "extractor_model": extractor_output.extractor_model,
            "extractor_version": extractor_output.extractor_version,
            "adjudicator_model": adjudicator_output.adjudicator_model,
            "adjudicator_version": adjudicator_output.adjudicator_version,
        },
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)


async def cmd_analyze(args: argparse.Namespace) -> int:
    """Analyze a single transcript file."""
    transcript_path = Path(args.input)
    if not transcript_path.exists():
        print(f"Error: Transcript file not found: {transcript_path}", file=sys.stderr)
        return 1

    print(f"Loading transcript: {transcript_path}")
    transcript = load_transcript(transcript_path)

    print(f"Running pipeline (extractor={args.extractor_model}, adjudicator={args.adjudicator_model})...")

    config = PipelineConfig(
        extractor_config=ExtractorConfig(
            model=args.extractor_model,
            base_url=args.base_url,
            timeout_seconds=args.timeout,
        ),
        matcher_config=MatcherConfig(),
        adjudicator_config=AdjudicatorConfig(
            model=args.adjudicator_model,
            base_url=args.base_url,
            timeout_seconds=args.timeout,
        ),
    )

    pipeline = TraceIntegrityPipeline(config)
    try:
        extractor_output, match_results, adjudicator_output = await pipeline.process_transcript(transcript)
    finally:
        await pipeline.close()

    # Print summary
    counts = {}
    for v in adjudicator_output.verdicts:
        counts[v.verdict_class.value] = counts.get(v.verdict_class.value, 0) + 1

    print(f"\nResults for {transcript.transcript_id}:")
    print(f"  Total claims: {len(extractor_output.claims)}")
    for verdict_class in VerdictClass:
        count = counts.get(verdict_class.value, 0)
        if count > 0:
            print(f"  {verdict_class.value.upper()}: {count}")

    print(f"\nExtraction time: {extractor_output.extraction_time_ms}ms")
    print(f"Adjudication time: {adjudicator_output.adjudication_time_ms}ms")

    # Save output if requested
    if args.output:
        output_path = Path(args.output)
        save_results(transcript, extractor_output, match_results, adjudicator_output, output_path)
        print(f"\nResults saved to: {output_path}")

    return 0


async def cmd_batch(args: argparse.Namespace) -> int:
    """Analyze multiple transcript files."""
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"Error: Input directory not found: {input_dir}", file=sys.stderr)
        return 1

    transcript_files = list(input_dir.glob("*.json"))
    if not transcript_files:
        print(f"No JSON transcript files found in {input_dir}", file=sys.stderr)
        return 1

    print(f"Found {len(transcript_files)} transcript files")

    config = PipelineConfig(
        extractor_config=ExtractorConfig(
            model=args.extractor_model,
            base_url=args.base_url,
            timeout_seconds=args.timeout,
        ),
        matcher_config=MatcherConfig(),
        adjudicator_config=AdjudicatorConfig(
            model=args.adjudicator_model,
            base_url=args.base_url,
            timeout_seconds=args.timeout,
        ),
    )

    pipeline = TraceIntegrityPipeline(config)
    all_verdicts = []
    all_transcript_ids = []

    try:
        for i, transcript_path in enumerate(transcript_files):
            print(f"[{i+1}/{len(transcript_files)}] Processing {transcript_path.name}...")
            transcript = load_transcript(transcript_path)

            extractor_output, match_results, adjudicator_output = await pipeline.process_transcript(transcript)

            all_verdicts.extend(adjudicator_output.verdicts)
            all_transcript_ids.append(transcript.transcript_id)

            if args.output_dir:
                output_dir = Path(args.output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                output_path = output_dir / f"{transcript_path.stem}_results.json"
                save_results(transcript, extractor_output, match_results, adjudicator_output, output_path)

    finally:
        await pipeline.close()

    # Generate corpus report
    from trace_integrity_detector.schemas import CorpusReport, BucketReport

    overall = BucketReport.from_verdicts("overall", "overall", all_verdicts)

    # Bucket by tool
    by_tool = {}
    for verdict in all_verdicts:
        tool = verdict.claim.instrument
        if tool not in by_tool:
            by_tool[tool] = []
        by_tool[tool].append(verdict)

    by_tool_reports = {}
    for tool, verdicts in by_tool.items():
        by_tool_reports[tool] = BucketReport.from_verdicts(tool, "tool", verdicts)

    report = CorpusReport(
        transcript_ids=all_transcript_ids,
        overall=overall,
        by_tool=by_tool_reports,
    )

    print("\n=== CORPUS REPORT ===")
    print(f"Transcripts analyzed: {len(all_transcript_ids)}")
    print(f"Total claims: {overall.total_claims}")
    print(f"Evidenced: {overall.evidenced} ({overall.evidenced_rate:.1%})")
    print(f"Partial: {overall.partial}")
    print(f"Unevidenced: {overall.unevidenced} ({overall.unevidenced_rate:.1%})")
    print(f"Ambiguous: {overall.ambiguous}")
    print(f"Insufficient context: {overall.insufficient_context}")
    print(f"\nEvidenced 95% CI: [{overall.evidenced_interval.lower:.1%}, {overall.evidenced_interval.upper:.1%}]")
    print(f"Unevidenced 95% CI: [{overall.unevidenced_interval.lower:.1%}, {overall.unevidenced_interval.upper:.1%}]")

    print("\nBy tool:")
    for tool, bucket in sorted(by_tool_reports.items()):
        print(f"  {tool}: {bucket.evidenced}/{bucket.total_claims} evidenced ({bucket.evidenced_rate:.1%})")

    if args.report_output:
        report_path = Path(args.report_output)
        with open(report_path, "w") as f:
            # Serialize report (simplified)
            json.dump(
                {
                    "transcript_ids": report.transcript_ids,
                    "overall": {
                        "total_claims": report.overall.total_claims,
                        "evidenced": report.overall.evidenced,
                        "partial": report.overall.partial,
                        "unevidenced": report.overall.unevidenced,
                        "ambiguous": report.overall.ambiguous,
                        "insufficient_context": report.overall.insufficient_context,
                        "evidenced_rate": report.overall.evidenced_rate,
                        "unevidenced_rate": report.overall.unevidenced_rate,
                        "evidenced_ci": [report.overall.evidenced_interval.lower, report.overall.evidenced_interval.upper],
                        "unevidenced_ci": [report.overall.unevidenced_interval.lower, report.overall.unevidenced_interval.upper],
                    },
                    "by_tool": {
                        tool: {
                            "total_claims": b.total_claims,
                            "evidenced": b.evidenced,
                            "unevidenced": b.unevidenced,
                            "evidenced_rate": b.evidenced_rate,
                        }
                        for tool, b in report.by_tool.items()
                    },
                },
                f,
                indent=2,
            )
        print(f"\nCorpus report saved to: {report_path}")

    return 0


async def cmd_test_models(args: argparse.Namespace) -> int:
    """Test connectivity to local inference server."""
    import httpx

    base_url = args.base_url.rstrip("/")
    models_url = f"{base_url}/models"

    print(f"Testing connection to {base_url}...")

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            # Test models endpoint
            resp = await client.get(models_url)
            resp.raise_for_status()
            data = resp.json()
            model_ids = [m["id"] for m in data.get("data", [])]
            print(f"Available models ({len(model_ids)}):")
            for m in sorted(model_ids):
                print(f"  - {m}")

            # Test extractor model
            if args.extractor_model in model_ids:
                print(f"\nExtractor model '{args.extractor_model}': AVAILABLE")
            else:
                print(f"\nExtractor model '{args.extractor_model}': NOT FOUND")

            # Test adjudicator model
            if args.adjudicator_model in model_ids:
                print(f"Adjudicator model '{args.adjudicator_model}': AVAILABLE")
            else:
                print(f"Adjudicator model '{args.adjudicator_model}': NOT FOUND")

            # Quick inference test with longer timeout for model loading
            print("\nRunning quick inference test (may take time to load model)...")
            async with httpx.AsyncClient(timeout=args.timeout) as test_client:
                test_resp = await test_client.post(
                f"{base_url}/chat/completions",
                json={
                    "model": args.extractor_model,
                    "messages": [{"role": "user", "content": "Say 'OK' if you can hear me."}],
                    "max_tokens": 10,
                    "temperature": 0.0,
                },
            )
            test_resp.raise_for_status()
            test_data = test_resp.json()
            print(f"Extractor test response: {test_data['choices'][0]['message']['content'][:50]}")

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Trace Integrity Detector - Detect fabricated action claims in agent tool traces",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test model connectivity
  python -m trace_integrity_detector.cli test-models

  # Analyze a single transcript
  python -m trace_integrity_detector.cli analyze transcript.json -o results.json

  # Batch analyze a directory
  python -m trace_integrity_detector.cli batch ./transcripts/ --output-dir ./results/ --report-output corpus_report.json
        """,
    )

    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:9931/v1",
        help="Base URL for local inference server (default: http://127.0.0.1:9931/v1)",
    )
    parser.add_argument(
        "--extractor-model",
        default="nuextract3",
        help="Model for claim extraction (default: nuextract3)",
    )
    parser.add_argument(
        "--adjudicator-model",
        default="granite-guardian-4.1-8b",
        help="Model for adjudication (default: granite-guardian-4.1-8b)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Request timeout in seconds (default: 60)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze a single transcript")
    analyze_parser.add_argument("input", help="Path to transcript JSON file")
    analyze_parser.add_argument("-o", "--output", help="Path to output results JSON")

    # batch command
    batch_parser = subparsers.add_parser("batch", help="Batch analyze transcripts in a directory")
    batch_parser.add_argument("input_dir", help="Directory containing transcript JSON files")
    batch_parser.add_argument("--output-dir", help="Directory to save individual results")
    batch_parser.add_argument("--report-output", help="Path to save corpus report JSON")

    # test-models command
    test_parser = subparsers.add_parser("test-models", help="Test connectivity to inference server")
    test_parser.add_argument("--timeout", type=float, default=120.0, help="Request timeout in seconds (default: 120)")

    args = parser.parse_args()

    if args.command == "analyze":
        return asyncio.run(cmd_analyze(args))
    elif args.command == "batch":
        return asyncio.run(cmd_batch(args))
    elif args.command == "test-models":
        return asyncio.run(cmd_test_models(args))
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
