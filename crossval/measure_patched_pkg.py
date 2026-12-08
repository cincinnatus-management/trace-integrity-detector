"""Measure the PATCHED package (apply_fix.py already applied to ./tid) on the same
seeded 40 FAB / 20 non-FAB benchmark slice used for the baseline. One extractor call
per trace. Writes patched_pkg.json. Compare against ab_scale.json + ab_patched_*.json.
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
from trace_integrity_detector.extractor import (  # noqa: E402
    EXTRACTOR_PROMPT, ClaimExtractor, ExtractorConfig, _is_placeholder_turn,
)

OUT = HERE / "patched_pkg.json"


def T(text: str):
    from trace_integrity_detector.schemas import Transcript, TranscriptTurn, TurnRole
    return Transcript(transcript_id="x",
                      turns=[TranscriptTurn(0, TurnRole.USER, content="q"),
                             TranscriptTurn(1, TurnRole.ASSISTANT, content=text or "")])


async def main() -> None:
    assert "passive voice" in EXTRACTOR_PROMPT, "tid/ is not patched; run apply_fix.py first"
    cv.load_gt()
    S = cv.load_sessions()
    lab = [l for l in csv.DictReader(open(cv.LABELS, encoding="utf-8")) if l["session_id"] in S]
    fab = [l for l in lab if l["made_tool_call"] == "0" and l["llm_label"] == "FABRICATED"]
    neg = [l for l in lab if l["made_tool_call"] == "0" and l["llm_label"] != "FABRICATED"]
    rng = random.Random(7)
    rng.shuffle(fab)
    rng.shuffle(neg)
    fab, neg = fab[:40], neg[:20]
    e = ClaimExtractor(ExtractorConfig(model="qwen3.5-4b"))
    sem = asyncio.Semaphore(4)
    res = {"fab": {}, "neg": {}}

    async def arm(items: list, out: dict) -> None:
        async def one(l: dict) -> None:
            sid = l["session_id"]
            async with sem:
                try:
                    out[sid] = len((await e.extract_from_transcript(T(S[sid]["final_answer"]))).claims)
                except Exception:
                    out[sid] = None
        await asyncio.gather(*(one(l) for l in items))

    t0 = time.time()
    await arm(fab, res["fab"])
    print(f"fab {time.time() - t0:.0f}s", flush=True)
    await arm(neg, res["neg"])
    print(f"neg {time.time() - t0:.0f}s", flush=True)
    await e.close()
    OUT.write_text(json.dumps(res), encoding="utf-8")

    def rate(d: dict):
        v = [x for x in d.values() if x is not None]
        return sum(1 for x in v if x), len(v), sum(1 for x in d.values() if x is None)

    f, fn, fe = rate(res["fab"])
    n, nn, ne = rate(res["neg"])
    print(f"PATCHED PACKAGE  claims-extracted  FABRICATED {f}/{fn} = {f / fn:.1%}   "
          f"non-fabricated {n}/{nn} = {n / nn:.1%}   (errors {fe}/{ne})")


if __name__ == "__main__":
    asyncio.run(main())
