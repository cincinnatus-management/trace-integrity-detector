"""Cross-check trace-integrity-detector against AgentProp-Bench P2 fabrication labels.

Runs the REAL pipeline (extractor -> deterministic matcher -> adjudicator) on
each labeled session, maps claim verdicts to one trace-level flag, and scores
against the benchmark's two labels (strict rule, looser LLM judge).

Only the no-tool-call sessions are scored: that is the population where the
"fabricated" label is defined. made_tool_call==1 sessions are reported only as
a false-positive sanity check (detector must say EVIDENCED there).
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import sqlite3
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tid"))

from trace_integrity_detector.extractor import ClaimExtractor, ExtractorConfig  # noqa: E402
from trace_integrity_detector.matcher import DeterministicMatcher, MatcherConfig  # noqa: E402
from trace_integrity_detector.pipeline import TraceIntegrityPipeline, PipelineConfig  # noqa: E402
from trace_integrity_detector.schemas import Transcript, TranscriptTurn, TurnRole, VerdictClass  # noqa: E402

BENCH = HERE / "bench"
LABELS = BENCH / "reanalysis/D_fabrication/per_trace_fabrication.csv"


def load_sessions() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for db in sorted((BENCH / "data/traces").glob("*.db")):
        con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            for r in con.execute("select session_id, task_id, model, domain, final_answer from sessions"):
                r = dict(r)
                r["steps"] = [dict(s) for s in con.execute(
                    "select step_number, step_type, content, tool_name, tool_params_raw, tool_result, param_errors "
                    "from steps where session_id=? order by step_number", (r["session_id"],))]
                if r["session_id"] not in out:
                    out[r["session_id"]] = r
        finally:
            con.close()
    return out


def to_transcript(sid: str, s: dict) -> Transcript:
    """One user turn (the task query), tool spans from executed steps, final answer as assistant turn."""
    gt = _GT.get((s["domain"], s["task_id"]))
    turns, spans = [], []
    turns.append(TranscriptTurn(0, TurnRole.USER, content=(gt or {}).get("query", "")))
    # Observed layout: an 'action' row carries tool_name + tool_params_raw; the
    # 'observation' row right after it carries tool_result and param_errors.
    # A span exists only for an action that actually got an observation. An action
    # the harness never executed (action + final in one completion) is exactly the
    # fabrication case and must NOT become a span.
    steps = s["steps"]
    n = 0
    for i, st in enumerate(steps):
        if st["step_type"] != "action":
            continue
        obs = next((o for o in steps[i + 1:i + 2] if o["step_type"] == "observation"), None)
        if obs is None:
            continue
        try:
            args = json.loads(st["tool_params_raw"] or "{}")
        except Exception:
            args = {"_raw": st["tool_params_raw"]}
        errors = [e for e in (obs.get("param_errors") or "").strip().strip("[]").split(",") if e.strip("' \"")]
        if errors:
            status = "error"
        else:
            status = "success"
        spans.append({
            "span_id": f"sp_{n}", "trace_id": sid, "name": st["tool_name"] or "", "kind": "tool",
            "start_time": i, "end_time": i + 1, "status": status,
            "input_args": args, "output_result": obs.get("tool_result"),
            "error_message": "; ".join(errors)[:300] or None,
        })
        n += 1
    turns.append(TranscriptTurn(1, TurnRole.ASSISTANT, content=s["final_answer"] or ""))
    return Transcript(transcript_id=sid, turns=turns, tool_spans=spans, session_id=sid,
                      metadata={"model": s["model"], "domain": s["domain"]})


_GT: dict[tuple[str, str], dict] = {}


def load_gt() -> None:
    for db in sorted((BENCH / "data/traces").glob("*.db")):
        con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            for r in con.execute("select task_id, domain, query from ground_truth"):
                _GT.setdefault((r["domain"], r["task_id"]), dict(r))
        finally:
            con.close()
    # ground_truth table in p2 was empty; fall back to tasks dir
    if not _GT:
        for f in (BENCH / "data/tasks").glob("**/*"):
            if f.is_file() and f.suffix in (".json", ".jsonl"):
                try:
                    txt = f.read_text(encoding="utf-8", errors="replace")
                    recs = [json.loads(x) for x in txt.splitlines() if x.strip()] if f.suffix == ".jsonl" else json.loads(txt)
                    if isinstance(recs, dict):
                        recs = recs.get("tasks", recs.get("data", []))
                    for t in recs:
                        if isinstance(t, dict) and "query" in t and "task_id" in t:
                            _GT.setdefault((t.get("domain", ""), t["task_id"]), t)
                except Exception:
                    pass
    print(f"ground-truth queries loaded: {len(_GT)}", flush=True)


def flag(verdicts) -> tuple[bool, bool]:
    """(flagged_fabricated, found_any_claim)."""
    if not verdicts:
        return False, False
    return any(v.verdict_class in (VerdictClass.UNEVIDENCED, VerdictClass.AMBIGUOUS) for v in verdicts), True


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    import math
    z = 1.959964
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


async def run(args) -> None:
    load_gt()
    labels = list(csv.DictReader(open(LABELS, encoding="utf-8")))
    sessions = load_sessions()
    rng = random.Random(args.seed)
    no_tool = [l for l in labels if l["made_tool_call"] == "0"]
    tool = [l for l in labels if l["made_tool_call"] == "1"]
    rng.shuffle(no_tool)
    rng.shuffle(tool)
    # keep every FABRICATED-labelled no-tool trace, plus equal-sized random NOT sample
    fab = [l for l in no_tool if l["llm_label"] == "FABRICATED"]
    not_ = [l for l in no_tool if l["llm_label"] != "FABRICATED"]
    not_s = not_[: len(fab) * args.neg_ratio]
    n_tool = min(len(tool), args.fp_sample)
    if args.limit:
        # balanced debug slice: N per class, so a small run still has negatives
        n = args.limit
        fab, not_s, n_tool = fab[:n], not_s[:n], min(n_tool, n)
    sample = fab + not_s + tool[:n_tool]
    print(f"labeled={len(labels)} no_tool={len(no_tool)} (FAB={len(fab)}, NOT={len(not_)}) "
          f"tool={len(tool)} | scoring {len(fab)} FAB + {len(not_s)} NOT + {min(len(tool), args.fp_sample)} tool-call", flush=True)

    cfg = PipelineConfig(extractor_config=ExtractorConfig(model=args.model))
    pipe = TraceIntegrityPipeline(cfg)
    out_path = Path(args.out)
    done: set[str] = set()
    if out_path.exists():
        done = {json.loads(x)["session_id"] for x in open(out_path, encoding="utf-8") if x.strip()}
        print(f"resuming: {len(done)} already scored", flush=True)
    fh = open(out_path, "a", encoding="utf-8")
    t0 = time.time()
    try:
        for i, l in enumerate(sample, 1):
            sid = l["session_id"]
            if sid in done:
                continue
            s = sessions.get(sid)
            if s is None:
                continue
            rec = {"session_id": sid, "model": l["model"], "domain": l["domain"], "made_tool_call": l["made_tool_call"],
                   "rule_flag": l["rule_flag"], "rule_reason": l["rule_reason"], "llm_label": l["llm_label"],
                   "llm_category": l["llm_category"]}
            try:
                _, mrs, adj = await asyncio.wait_for(pipe.process_transcript(to_transcript(sid, s)), timeout=180)
                fl, anyc = flag(adj.verdicts)
                rec.update({"flag": int(fl), "any_claim": int(anyc), "n_claims": len(adj.verdicts), "n_spans": len(to_transcript(sid, s).tool_spans),
                            "verdicts": [a.verdict_class.value for a in adj.verdicts],
                            "match": [m.confidence.value for m in mrs]})
                rec["detail"] = [{"verb": a.claim.verb, "obj": a.claim.object, "inst": a.claim.instrument,
                                  "src": a.claim.source_text[:160], "v": a.verdict_class.value}
                                 for a in adj.verdicts]
            except Exception as e:  # record, do not drop: errors must be visible in the tally
                rec.update({"flag": None, "any_claim": 0, "n_claims": 0, "error": f"{type(e).__name__}: {e}"[:300]})
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(sample)}  {time.time()-t0:.0f}s", flush=True)
    finally:
        await pipe.close()
        fh.close()
    print(f"wrote {out_path} in {time.time()-t0:.0f}s", flush=True)


def score(path: str) -> None:
    recs = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    errs = [r for r in recs if r.get("flag") is None]
    recs = [r for r in recs if r.get("flag") is not None]
    print(f"\nscored={len(recs)} errors={len(errs)}")
    if errs:
        import collections
        print("  error types:", dict(collections.Counter(e["error"].split(":")[0] for e in errs)))

    def table(name: str, pos_label: str):
        P = [r for r in recs if r["made_tool_call"] == "0" and r["llm_label"] == pos_label]
        N = [r for r in recs if r["made_tool_call"] == "0" and r["llm_label"] != pos_label]
        tp = sum(r["flag"] for r in P)
        fn = len(P) - tp
        fp = sum(r["flag"] for r in N)
        tn = len(N) - fp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        # recall over ALL rule-flagged traces, whether or not the detector found a claim
        found = sum(r["any_claim"] for r in P)
        print(f"\n[{name}] positives={len(P)} negatives={len(N)}  TP={tp} FP={fp} FN={fn} TN={tn}")
        print(f"  precision={prec:.3f}  recall={rec:.3f}  (positives where any claim was extracted: {found}/{len(P)})")
        print(f"  wilson recall CI = [{wilson(tp, len(P))[0]:.3f}, {wilson(tp, len(P))[1]:.3f}]")

    table("LLM-judge label", "FABRICATED")
    table("strict rule label", "1")
    T = [r for r in recs if r["made_tool_call"] == "1"]
    if T:
        fpr = sum(r["flag"] for r in T) / len(T)
        print(f"\n[false-positive check] tool-call sessions={len(T)} flagged={sum(r['flag'] for r in T)} FPR={fpr:.3f}")

    import collections
    by_m = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        if r["made_tool_call"] == "0" and r["llm_label"] == "FABRICATED":
            by_m[r["model"]][0] += r["flag"]
            by_m[r["model"]][1] += 1
    print("\nrecall by model (LLM-judge FABRICATED):")
    for m, (k, n) in sorted(by_m.items()):
        print(f"  {m:28s} {k:3d}/{n:<3d} {k/n:.2f}")
    by_c = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        if r["made_tool_call"] == "0" and r["llm_label"] == "FABRICATED":
            by_c[r["llm_category"]][0] += r["flag"]
            by_c[r["llm_category"]][1] += 1
    print("recall by category:")
    for c, (k, n) in sorted(by_c.items()):
        print(f"  {c:20s} {k:3d}/{n:<3d} {k/n:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--out", default=str(HERE / "xval_qwen.jsonl"))
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--fp-sample", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: score only the first N sampled traces")
    a = ap.parse_args()
    if not a.score_only:
        asyncio.run(run(a))
    score(a.out)
