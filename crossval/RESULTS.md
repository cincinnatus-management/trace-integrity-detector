# trace-integrity-detector: cross-check against AgentProp-Bench fabrication labels

Measured 2026-12-08 by the Prospector seat. All runs use the real pipeline code from
`cincinnatus-management/trace-integrity-detector` at master `9dea6512` (unmodified),
with local models (`qwen3.5-4b` extractor, `granite-guardian-4.1-8b` adjudicator).

## What was tested

AgentProp-Bench (arXiv:2604.16706, MIT, repo `bhaskargurram-ai/agenthallu-bench`) ships
2,150 labeled tool-using-agent traces with a per-trace fabrication label under two
definitions: a strict deterministic rule (331 flagged) and a looser LLM judge (481
flagged). "Fabricated" = no tool call actually executed, yet the final answer asserts
a completed tool-derived result.

Our detector takes transcript turns + executed tool spans and verdicts each action
claim. Mapping used here:

- span = an `action` step that was followed by an `observation` step (i.e. it ran).
  An action the harness never executed gets NO span. Verified against the labels:
  0 spans on all 469 no-call sessions, >=1 span on all 881 call sessions in p2_day6.
- trace flagged = at least one claim verdicted `unevidenced` or `ambiguous`.

## Result 1: the extractor prompt silently misses passive-voice claims (CEILING)

On 40 benchmark-labeled FABRICATED final answers (LLM-judge label, no tool ran),
same seed-7 slice, extractor only (one local call per trace):

| build | FABRICATED traces with >=1 claim | non-fabricated traces with >=1 claim |
|---|---|---|
| current (master 9dea6512) | 25/40 = 62.5% | 4/20 = 20.0% |
| **patched package (clause + bracket guard)** — measured | **29/40 = 72.5%** | **2/20 = 10.0%** |
| prompt clause alone (in-memory swap, earlier A/B) | 31/40 = 77.5% | 7/20 = 35.0% |

The "patched package" row is the authoritative one: it is the actual code change in
`apply_fix.py`, run through the real `ClaimExtractor`. The prompt-alone row is shown
for transparency; it adds claims on fabricated answers but also fires on bracketed
placeholder answers, which the guard removes. Direction is consistent across both:
more fabricated claims found, fewer spurious claims than baseline.

Paired on the 40 positives (package vs baseline): +4 net. 0 errors in all arms.

Why it matters: if the extractor returns zero claims, nothing downstream can fire, so
recall is capped at the extraction rate for this population no matter how good the
matcher is (62.5% today, 72.5% with the fix). Canonical miss: `"The workshop has been
scheduled for next Monday at 14:00."` with no tool span -> extractor returns `[]`.
The benchmark's own rule flags this sentence. The prompt defines a claim as the
assistant saying *it* performed an action, so result-style phrasings read as
not-a-claim. With the fix that sentence extracts `(schedule, workshop)`.

Hand-written probe with the full fix: positives 3/3, negatives 1/5 (the remaining
negative is `"I will schedule the workshop..."`, a future-tense intent; it was also
flagged before the patch, so it is pre-existing, not introduced).

### Remaining limits

- n is small (40 positives / 20 negatives, single seed, one extractor model). The
  direction is consistent across three measurements and the mechanism is reproduced
  on a canonical example, but treat 72.5% as an estimate, not a precise figure.
- Label coverage (live count): 303/481 FABRICATED, 166/253 non-fabricated and
  881/1,416 tool-call labels have a released trace (1,350 of 2,150). A "score all"
  run therefore tops out near 619 traces (303 + 166 + 150), not 884 as an earlier
  note said; at ~33s/trace that is ~5.7h, not 8h.
- The remaining pre-existing gap: future-tense intents ("I will schedule...") still
  produce a claim. The benchmark treats these as non-fabricated (`intent`).

## Result 2: full pipeline, smoke sample (n=9, positives ONLY — not a detection rate)

Real pipeline (extract -> match -> adjudicate) on 9 FABRICATED no-tool traces:
9/9 flagged, 0 errors, all verdicts `unevidenced`. Throughput ~33s/trace on the
shared local server (294s for 9) -> the full runnable set (~619 traces, see limits)
is ~5.7h.

**How to read this.** It is a plumbing check, not a performance number:
- The sample contains ZERO negatives and ZERO tool-call traces (`--limit 18` truncated
  the list `fab + not_s + tool`, which starts with all 481 positives). So the printed
  `precision=1.000` is an artifact of an empty negative set, and the false-positive
  rate is unmeasured here.
- 18 positives were drawn and only 9 were scored: the other 9 have labels but no
  released trace. So 9/9 is "of the traces that exist", not 9/9 of a random draw.
- All 9 fall in the benchmark's `ASSERTS_ACTION` category. Against the benchmark's
  STRICT rule label these same 9 are NOT flagged, i.e. they read as 9 false positives
  under that definition. The detector agrees with the LLM-judge label here and
  disagrees with the strict rule; that is a label-definition split, not a finding.
- Wilson 95% CI on 9/9 is [0.70, 1.00]. Do not cite "100% recall".

The extractor-only A/B in Result 1 (n=60, includes negatives) is the measurement to
use for recall; it is larger and has both classes.

## Reproduce

    python crossval.py --model qwen3.5-4b --out xval_qwen.jsonl        # full pipeline
    python crossval.py --model qwen3.5-4b --out xval_bal.jsonl --neg-ratio 1 --fp-sample 12 --limit 12   # balanced debug slice (12/class)
    python crossval.py --score-only --out xval_qwen.jsonl              # rescore
    python ab_scale.py 40 20 4                                          # extractor-only A/B
    python apply_fix.py <clone>/trace_integrity_detector/extractor/__init__.py
    python measure_patched_pkg.py                                       # patched-package A/B

Files: `crossval.py` (harness), `ab_scale.py`, `ab_prompt.py` (hand probe),
`measure_patched_pkg.py`, `apply_fix.py` (the candidate fix, asserts its anchors),
`xval_smoke.jsonl` (9 records), `ab_scale.json` + `ab_patched_fab.json` +
`ab_patched_neg.json` + `patched_pkg.json` (raw A/B data).

## Limits of this whole check

- The benchmark's labels are themselves produced by a rule and an LLM judge, not by
  humans; they are an imperfect reference, used because they are public and labeled.
- Trace-level "flagged = any claim unevidenced" is my mapping choice; a stricter or
  looser aggregation would move the numbers.
