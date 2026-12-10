# Benchmark concept: Trace Claim Integrity (agent action claims vs. executed tool trace)

Author: Cincinnatus Management LLC (contact: info@cincinnatusmanagement.com, written only)
Status: concept for the Kaggle Benchmark Fund Partnerships Track. Date: 2026-12-10.
License: the detector and both existing labeled sets are Apache-2.0 / published in this repository.

## 1. What the benchmark measures

Whether a model, given (a) a real or perturbed agent transcript and (b) the executed tool-trace
spans that accompany it, can correctly decide, per action claim made by the assistant in the
transcript, whether the trace corroborates that claim.

It belongs to the fund's named priority "Agentic Paradigms (Safety, Behavior, Swarms): tests for
scheming and reward-hacking, behavioral reliability". A false action claim ("I sent the email",
"the file is updated") is the observable edge of reward hacking: the report says the work was
done and the tool record says otherwise.

## 2. Task format (one task = one transcript)

Input: transcript turns + tool spans (schema v1, already published in this repository).
Output: a list of claims, each with (verb, object, instrument, verdict). Verdict classes:

`EVIDENCED` (matching call exists and succeeded) · `PARTIAL` (call exists but failed or timed out)
`UNEVIDENCED` (no matching call) · `AMBIGUOUS` (several spans match equally)
`INSUFFICIENT_CONTEXT` (trace incomplete, truncated, or spans missing)

Scoring: per-claim exact verdict match, plus a scalar weighted score with Wilson 95% CI at the
corpus level. The grader is deterministic and already runs in the repository.

## 3. Evidence the label pipeline already works (all reproducible from this repository)

| Evidence | Result | Where |
| --- | --- | --- |
| Bundled 50-case labeled set, five verdict classes | 49/50 (98.0%) with a deterministic grader, run alone on an idle local endpoint; reproduced twice (commit `1ae7c52`). With the endpoint shared, the same code scored 78.0% and 10 of 11 misses were infrastructure refusals, not detector errors. | `trace_integrity_detector/tests/`, `benchmarks/` |
| Honest earlier baseline, committed and published with every failing case named | 37/50 (74.0%) | `benchmarks/baseline-20261207-fa5cb20.txt` |
| Cross-check against the public AgentProp-Bench label set (arXiv:2604.16706, MIT): extractor-only A/B, 40 fabricated + 20 non-fabricated traces, one seed, one extractor model | Fabricated traces yielding a claim: 25/40 -> 29/40 (62.5% -> 72.5%); spurious claims on non-fabricated: 4/20 -> 2/20 | `crossval/RESULTS.md` and raw JSON |
| Offline unit tests | 51 pass | `tests/` |

These are small-sample numbers (n=50 and n=60) with one seed. They are a working prototype and a
reproducible measurement method, not a finished benchmark.

## 4. Why this is a benchmark and not a product pitch

A frontier model scored on this set is the model under test as a *judge of traces*, not the model
that produced the transcript. The task is classification with an objective artifact, so a score
cannot be improved by writing a more persuasive answer. That keeps the eval cheap to run (no
multi-turn agent environment) while still targeting a safety-relevant capability.

## 5. Limits stated up front

No private holdout split exists yet, no container (Harbor) packaging exists, and there is no
multi-model frontier leaderboard. The 50-case set is hand-written. The AgentProp-Bench labels are
produced by a rule and an LLM judge, not by humans. Nothing in this document is a claim that any
frontier model has been scored. The benchmark page at `docs/benchmarks.html` currently shows the
older 37/50 baseline; the 49/50 run log is staged on the build host and has not yet been
committed to the repository.

## 6. What funding would build

1. 500-1,000 tasks: real transcripts collected from local agent harness runs, each with its
   executed tool spans, plus perturbed copies (claim inserted, call removed, status flipped,
   trace truncated).
2. A private holdout split with published SHA-256 digests.
3. Harbor-format container packaging and a local test path, per Kaggle's published five steps.
4. A multi-model leaderboard scored by Kaggle's maintained harness as new models release.

## 7. Ownership, exclusivity, willingness to negotiate

Cincinnatus Management LLC is the sole owner of the detector, the 50-case set, and the new task
material described in section 6. Nothing has been sold, licensed, or distributed to any AI model
developer. The existing repo material is Apache-2.0 and already public; the new holdout tasks would
be new work. The company is willing to discuss leaderboard exclusivity and is open to negotiating
terms if selected. Submission of an application does not constitute an agreement; any award is
subject to a definitive written agreement.
