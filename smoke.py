#!/usr/bin/env python3
"""A few points of each tuning mode on one GPU, to catch problems before the
long stages: run after preflight.py passes.

    python3 smoke.py            # GPU 0
    python3 smoke.py --gpu 3

Runs tune.py with --limit on one decode, one batched-decode and one prefill
job (and prefill-batch on the installed prefill rows) into runs/smoke/, then
checks every point measured "ok" and a decision was written. ~10 min.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TUNE = "benchmarks/kernels/rocm_rdna_hip_attn/tools/tune.py"
M = 2
CASES = {
    # Muse Glimmer TP4 shapes: no rows yet, so these also check tuning from
    # scratch (ranked by roofline, no current row).
    "decode": f"--hq 8 --hkv 1 --head-dim 128 --m {M} --limit 8",
    "decode_window": f"--hq 8 --hkv 1 --head-dim 128 --window 2048 --m {M} --limit 6",
    "decode_batch": f"--hq 8 --hkv 1 --head-dim 128 --window 2048 --m {M} --limit 6 --batch "
    f"2q{M}s4k 8q{M}s8k 64q{M}s1k q{M}s32k_15q{M}s1k",
    "prefill": "--prefill --hq 8 --hkv 1 --head-dim 128 --window 2048 --limit 6",
    # An existing shape (prefill-batch needs prefill rows).
    "prefill_batch": "--prefill-batch --hq 32 --hkv 8 --head-dim 128",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", default="0")
    p.add_argument("--only", nargs="+", choices=list(CASES))
    a = p.parse_args()
    out = ROOT / "runs" / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HIP_VISIBLE_DEVICES=a.gpu, PYTHONDONTWRITEBYTECODE="1")
    env.setdefault("RDNA_TABLES", "headers")
    failed = []
    for name, args in CASES.items():
        if a.only and name not in a.only:
            continue
        pts, dec, log = out / f"{name}.points.jsonl", out / f"{name}.decisions.jsonl", out / f"{name}.log"
        for f in (pts, dec):
            f.unlink(missing_ok=True)
        cmd = [sys.executable, "-u", TUNE, *args.split(), "--decisions", str(dec)]
        if name != "prefill_batch":
            cmd += ["--points", str(pts)]
        print(f"== {name}: {' '.join(cmd[2:])}", flush=True)
        with open(log, "w") as fh:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        problems = []
        if rc != 0:
            problems.append(f"exit code {rc}")
        if pts.exists():
            recs = [json.loads(x) for x in pts.read_text().splitlines() if x.strip()]
            bad = [r for r in recs if r.get("status") != "ok"]
            if not recs:
                problems.append("no points recorded")
            for r in bad[:3]:
                problems.append(f"point {r.get('status')}: {(r.get('error') or '')[:300]}")
        elif name != "prefill_batch":
            problems.append("no points file")
        if not dec.exists() or not dec.read_text().strip():
            problems.append("no decision written")
        if problems:
            failed.append(name)
            print(f"   FAIL ({log}):")
            for x in problems:
                print(f"     {x}")
            tail = log.read_text().splitlines()[-15:]
            print("     log tail:\n       " + "\n       ".join(tail))
        else:
            print("   ok")
    print("\nsmoke passed" if not failed else f"\nsmoke FAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
