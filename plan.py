#!/usr/bin/env python3
"""Write the job lists of the Muse Glimmer (TP4) tuning campaign.

Muse Glimmer 1.0/1.5 30B: 32 query heads, 2 KV heads, head dim 128, 13 full and
39 sliding-window (2048) layers. At TP4 a rank has 8 query heads and 1 (replicated)
KV head, so the kernel needs 8/1/128 at window 0 and window 2048. Rows are tuned
at page 16; --apply --block-sizes 16 32 also writes them for page 32 (the target's
page with the DFlash drafter at TP4).

One job is one tools/tune.py invocation. Stages:

  prefill        --prefill per shape                              2 jobs
  decode         one sequence, per shape and M 1..8              16 jobs
  decode_batch   batched decode, per shape and M 1..8            16 jobs
  -- apply prefill decisions (headers; no rebuild) --
  prefill_batch  --prefill-batch per shape (reads the applied prefill rows)  2 jobs

    python3 plan.py
    python3 plan.py --shapes 8/1/128 8/1/128/w2048 16/1/128   # other shapes
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
TUNE = "benchmarks/kernels/rocm_rdna_hip_attn/tools/tune.py"
STAGES = ("prefill", "decode", "decode_batch", "prefill_batch")

# The fork README's batch specs (sized to fit the 64 MiB decode scratch).
BATCH_SPECS = (
    "2q{m}s4k 2q{m}s32k 4q{m}s16k 8q{m}s4k 8q{m}s8k 12q{m}s2k "
    "16q{m}s2k 32q{m}s1k 64q{m}s1k q{m}s32k_15q{m}s1k"
)


# (hq, hkv, d, window): Muse Glimmer at TP4.
GLIMMER_TP4 = [(8, 1, 128, 0), (8, 1, 128, 2048)]


def shape_id(hq, hkv, d, win) -> str:
    return f"{hq}-{hkv}-{d}" + (f"-w{win}" if win else "")


def jobs(stage: str, shapes) -> list[tuple[str, str]]:
    out = []
    for hq, hkv, d, win in shapes:
        base = f"--hq {hq} --hkv {hkv} --head-dim {d}" + (f" --window {win}" if win else "")
        sid = shape_id(hq, hkv, d, win)
        if stage == "prefill":
            out.append((f"{sid}", f"--prefill {base}"))
        elif stage == "prefill_batch":
            out.append((f"{sid}", f"--prefill-batch {base}"))
    if stage in ("decode", "decode_batch"):
        # M 2..8 (spec decode, the weakest cells today) before M 1, and
        # shape-major within each M so every shape gets early coverage.
        for m in (2, 3, 4, 5, 6, 7, 8, 1):
            for hq, hkv, d, win in shapes:
                base = f"--hq {hq} --hkv {hkv} --head-dim {d}" + (
                    f" --window {win}" if win else ""
                )
                extra = f" --batch {BATCH_SPECS.format(m=m)}" if stage == "decode_batch" else ""
                out.append((f"{shape_id(hq, hkv, d, win)}-m{m}", f"{base} --m {m}{extra}"))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    p.add_argument("--shapes", nargs="+", help="only these, as Hq/Hkv/D or Hq/Hkv/D/wW")
    a = p.parse_args()
    shapes = list(GLIMMER_TP4)
    if a.shapes:
        shapes = []
        for spec in a.shapes:
            parts = spec.split("/")
            win = int(parts[3].lstrip("w")) if len(parts) > 3 else 0
            shapes.append((int(parts[0]), int(parts[1]), int(parts[2]), win))
    for stage in a.stages:
        d = RUNS / stage
        d.mkdir(parents=True, exist_ok=True)
        js = jobs(stage, shapes)
        (d / "jobs.txt").write_text("".join(f"{jid}\t{TUNE} {args}\n" for jid, args in js))
        print(f"{stage}: {len(js)} jobs -> {d / 'jobs.txt'}")
    print(f"{len(shapes)} shapes: " + ", ".join(shape_id(*s) for s in shapes))


if __name__ == "__main__":
    main()
