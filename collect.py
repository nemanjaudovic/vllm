#!/usr/bin/env python3
"""Merge a stage's per-job decisions into runs/<stage>/decisions.jsonl (the
file `tune.py --apply` takes) and print what was won.

    python3 collect.py prefill
    python3 collect.py decode decode_batch
"""

import json
import math
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def geomean(xs):
    xs = [x for x in xs if x and math.isfinite(x) and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def collect(stage: str) -> None:
    files = sorted((RUNS / stage / "decisions").glob("*.jsonl"))
    decs = []
    for f in files:
        lines = [x for x in f.read_text().splitlines() if x.strip()]
        if lines:
            decs.append((f.stem, json.loads(lines[-1])))  # the last run's
    out = RUNS / stage / "decisions.jsonl"
    out.write_text("".join(json.dumps(d) + "\n" for _, d in decs))
    print(f"== {stage}: {len(decs)} decisions -> {out}")
    if stage in ("decode", "decode_batch"):
        acc = [(j, d) for j, d in decs if d.get("accepted")]
        print(f"   accepted {len(acc)}/{len(decs)}; geomean weighted score of accepted "
              f"{geomean([d['score'] for _, d in acc]):.3f}")
        for j, d in sorted(acc, key=lambda x: -x[1]["score"])[:15]:
            fin = max((r for r in d["finalists"] if r["knobs"] == d["winner"]), key=lambda r: r["score"], default=None)
            worst = fin["worst"] if fin else float("nan")
            print(f"   {j:<22} score {d['score']:.3f} worst cell {worst:.3f}")
    elif stage == "prefill":
        for j, d in decs:
            steps = d.get("steps", [])
            changed = [s for s in steps if s.get("winner") != s.get("current")]
            print(f"   {j:<16} {len(changed)}/{len(steps)} steps changed, "
                  f"geomean vs TRITON_ATTN {geomean([s.get('speedup') for s in steps]):.2f}x")
    elif stage == "prefill_batch":
        for j, d in decs:
            print(f"   {j:<16} {len(d.get('cells', []))} cells")


if __name__ == "__main__":
    for s in sys.argv[1:] or ["prefill"]:
        collect(s)
