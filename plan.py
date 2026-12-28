#!/usr/bin/env python3
"""Write the job lists of the gfx1100 tuning campaign.

One job is one tools/tune.py invocation. Stages, in the order they must run:

  prefill        --prefill per shape (all steps of M)            33 jobs
  -- apply prefill decisions, rebuild vLLM (see TUNING.md) --
  prefill_batch  --prefill-batch per shape (needs the new prefill rows in _C)
  decode         one sequence, per shape and M (M 2..8 first, then M 1)
  decode_batch   batched decode, per shape and M, over batch specs

Shapes are read from kGfx1100DecodeConfigs in csrc/rocm (page 16 rows);
--apply copies a winner to every page size the table has for the shape, so
the hybrid-page variants (528, 544, 784, 1056, 32, 64) are not tuned apart.

    python3 plan.py                    # all stages
    python3 plan.py --stages decode    # one stage
    python3 plan.py --shapes 32/4/128 16/2/128 --stages decode
"""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
TUNE = "benchmarks/kernels/rocm_rdna_hip_attn/tools/tune.py"
STAGES = ("prefill", "prefill_batch", "decode", "decode_batch")

# The fork README's batch specs (sized to fit the 64 MiB decode scratch).
BATCH_SPECS = (
    "2q{m}s4k 2q{m}s32k 4q{m}s16k 8q{m}s4k 8q{m}s8k 12q{m}s2k "
    "16q{m}s2k 32q{m}s1k 64q{m}s1k q{m}s32k_15q{m}s1k"
)


def table_shapes() -> list[tuple[int, int, int, int]]:
    """(hq, hkv, d, window) of every page-16 row of gfx1100's decode table."""
    text = (ROOT / "csrc/rocm/rdna_decode_configs.h").read_text()
    m = re.search(r"kGfx1100DecodeConfigs\[\] = \{\n(.*?)\n\};", text, re.S)
    shapes = []
    for row in re.finditer(r"\{HeadDim::k(\d+), (\d+), (\d+), (\d+), \d+, \w+::\w+, (\d+),", m.group(1)):
        d, hq, hkv, win, page = map(int, row.groups())
        if page == 16 and (hq, hkv, d, win) not in shapes:
            shapes.append((hq, hkv, d, win))
    return shapes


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
    shapes = table_shapes()
    if a.shapes:
        want = set()
        for s in a.shapes:
            parts = s.split("/")
            win = int(parts[3].lstrip("w")) if len(parts) > 3 else 0
            want.add((int(parts[0]), int(parts[1]), int(parts[2]), win))
        missing = want - set(shapes)
        if missing:
            raise SystemExit(f"not in gfx1100's table: {sorted(missing)}")
        shapes = [s for s in shapes if s in want]
    for stage in a.stages:
        d = RUNS / stage
        d.mkdir(parents=True, exist_ok=True)
        js = jobs(stage, shapes)
        (d / "jobs.txt").write_text("".join(f"{jid}\t{TUNE} {args}\n" for jid, args in js))
        print(f"{stage}: {len(js)} jobs -> {d / 'jobs.txt'}")
    print(f"{len(shapes)} shapes: " + ", ".join(shape_id(*s) for s in shapes))


if __name__ == "__main__":
    main()
