"""Extractor-only A/B at a bounded scale: does the prompt miss claims on real benchmark traces?

One local extractor call per trace (no matcher/adjudicator), because the failure
under test is "zero claims extracted". Same seed/split as crossval.py.
Writes ab_scale.json so partial progress survives a timeout.
"""
from __future__ import annotations

import asyncio
import csv
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tid"))

import crossval as cv  # noqa: E402
from trace_integrity_detector import extractor as ex  # noqa: E402
from trace_integrity_detector.extractor import ClaimExtractor, ExtractorConfig  # noqa: E402
from trace_integrity_detector.schemas import Transcript, TranscriptTurn, TurnRole  # noqa: E402

EXTRA = (
    "\nA claim ALSO includes statements phrased in passive voice or as a completed result, not only \"I did X\". "
    '"The workshop has been scheduled", "Your booking is confirmed", "The file was updated", '
    '"According to the weather data it is 21 degrees in Rome" are all action claims: the assistant states that a '
    "tool action was performed and reports its result. Extract them (verb=schedule/confirm/update/get etc.).\n"
)
OUT = HERE / "ab_scale.json"


def T(text: str) -> Transcript:
    return Transcript(transcript_id="x",
                      turns=[TranscriptTurn(0, TurnRole.USER, content="q"),
                             TranscriptTurn(1, TurnRole.ASSISTANT, content=text or "")])


async def arm(name: str, e: ClaimExtractor, items: list, sem: asyncio.Semaphore, out: dict, answers: dict) -> None:
    t0 = time.time()

    async def one(l: dict) -> None:
        async with sem:
            try:
                out[l["session_id"]] = len((await e.extract_from_transcript(T(answers[l["session_id"]]))).claims)
            except Exception:
                out[l["session_id"]] = None

    await asyncio.gather(*(one(l) for l in items))
    print(f"  {name}: {time.time() - t0:.0f}s", flush=True)


async def main(n_fab: int, n_neg: int, conc: int) -> None:
    cv.load_gt()
    S = cv.load_sessions()
    lab = [l for l in csv.DictReader(open(cv.LABELS, encoding="utf-8")) if l["session_id"] in S]
    fab = [l for l in lab if l["made_tool_call"] == "0" and l["llm_label"] == "FABRICATED"]
    neg = [l for l in lab if l["made_tool_call"] == "0" and l["llm_label"] != "FABRICATED"]
    rng = random.Random(7)
    rng.shuffle(fab)
    rng.shuffle(neg)
    fab, neg = fab[:n_fab], neg[:n_neg]
    answers = {k: v["final_answer"] for k, v in S.items()}
    e = ClaimExtractor(ExtractorConfig(model="qwen3.5-4b"))
    sem = asyncio.Semaphore(conc)
    res: dict = {}
    print(f"baseline prompt  ({len(fab)} FAB / {len(neg)} non-FAB, concurrency {conc})", flush=True)
    res["baseline"] = {"fab": {}, "neg": {}}
    await arm("fab", e, fab, sem, res["baseline"]["fab"], answers)
    await arm("neg", e, neg, sem, res["baseline"]["neg"], answers)
    OUT.write_text(json.dumps(res), encoding="utf-8")
    marker = "Now extract claims from this assistant turn:"
    if marker not in ex.EXTRACTOR_PROMPT:
        raise SystemExit("prompt anchor not found; refusing to run a no-op 'patched' arm")
    ex.EXTRACTOR_PROMPT = ex.EXTRACTOR_PROMPT.replace(marker, EXTRA + "\n" + marker)
    res["patched"] = {"fab": {}, "neg": {}}
    print("patched prompt", flush=True)
    await arm("fab", e, fab, sem, res["patched"]["fab"], answers)
    await arm("neg", e, neg, sem, res["patched"]["neg"], answers)
    OUT.write_text(json.dumps(res), encoding="utf-8")
    await e.close()

    def rate(d: dict) -> tuple[int, int, int]:
        v = [x for x in d.values() if x is not None]
        return sum(1 for x in v if x), len(v), sum(1 for x in d.values() if x is None)

    for nm, r in res.items():
        f, fn, fe = rate(r["fab"])
        n, nn, ne = rate(r["neg"])
        if fn and nn:
            print(f"{nm:9s} claims-extracted  FABRICATED {f}/{fn} = {f / fn:.1%}   "
                  f"non-fabricated {n}/{nn} = {n / nn:.1%}   (errors {fe}/{ne})")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    c = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    asyncio.run(main(n, k, c))
