#!/usr/bin/env python3
"""Give the campaign's shapes untuned decode rows for M 2..8 (spec decode).

The campaign tunes M 1 only (plan.py). The CI test
(test_decode_configs_are_well_formed) needs every shape in the decode tables to
have rows for every M 1..8, one sequence and batched, fp16 and bf16, so this
fills each missing M 2..8 row with the knobs of the same row (M, dtype, single
or batched) of a donor shape: an existing window-0 shape of the same head dim
and GQA ratio (Hq/Hkv), the one with the fewest KV heads. Rows already present
(e.g. tuned with plan.py --m 2 ...) are kept. Run after the decode decisions are
applied; merge_arches.py runs it for every family.

    python3 seed_spec.py                      # all families, pages 16 and 32
    python3 seed_spec.py --families Gfx1100 --check   # + correctness on this GPU
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "benchmarks/kernels/rocm_rdna_hip_attn/tools"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT / "benchmarks/attention_benchmarks"))
sys.path.insert(0, str(ROOT))
os.environ["RDNA_TABLES"] = "headers"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

FAMILIES = ("Gfx1151", "Gfx1150", "Gfx1201", "Gfx1100")
OPS = {"rdna_decode_configs": 0, "rdna_decode_batch_configs": 1}
SPEC_M = range(2, 9)


def donor(rows, f, hq, hkv, d):
    """The donor shape (hq, hkv) for (hq, hkv, d), from one table's rows."""
    have = {(r[f["num_q_heads"]], r[f["num_kv_heads"]]) for r in rows
            if r[f["head_size"]] == d and r[f["window"]] == 0}
    same = sorted((k for k in have if k[0] * hkv == k[1] * hq and k != (hq, hkv)), key=lambda k: k[1])
    if not same:
        raise SystemExit(f"no donor shape with D={d} and GQA {hq // hkv}")
    return same[0]


def seed(fam, shapes, pages) -> None:
    import tune
    import vllm.v1.attention.ops.rocm_rdna_hip as R

    names = R.DECODE_CONFIG_FIELDS
    f = {n: i for i, n in enumerate(names)}
    for op, batched in OPS.items():
        path = TOOLS.parents[3] / "csrc/rocm" / f"{op}.h"
        lines, rows = tune.read_configs(path, fam, names)
        key = lambda r: tuple(r[f[n]] for n in ("num_q_heads", "num_kv_heads", "head_size", "window", "max_query_len", "dtype", "page_size"))
        have = {key(r) for r in rows}
        added = []
        for hq, hkv, d, win in shapes:
            dq, dkv = donor(rows, f, hq, hkv, d)
            src = {(r[f["max_query_len"]], r[f["dtype"]]): r for r in rows
                   if (r[f["num_q_heads"]], r[f["num_kv_heads"]], r[f["head_size"]], r[f["window"]]) == (dq, dkv, d, 0)
                   and r[f["page_size"]] == 16}
            for m in SPEC_M:
                for dt in (0, 1):
                    for page in pages:
                        r = list(src[(m, dt)])
                        r[f["num_q_heads"]], r[f["num_kv_heads"]], r[f["window"]], r[f["page_size"]] = hq, hkv, win, page
                        if key(r) not in have:
                            added.append(r)
                            have.add(key(r))
            print(f"{fam} {op}: {hq}/{hkv}/{d} w{win} from {dq}/{dkv}/{d}")
        if added:
            tune.write_configs(path, lines, rows + added, names, fam)
        print(f"{fam} {op}: {len(added)} rows added")



def check(fam, shapes, pages) -> bool:
    """Correctness of the shapes' M 2..8 rows on this GPU, as tune.py checks
    points."""
    import jit
    import tables
    import torch
    import tune
    import vllm.v1.attention.ops.rocm_rdna_hip as R

    jit.install()
    f = {n: i for i, n in enumerate(R.DECODE_CONFIG_FIELDS)}
    rows = [(b, r) for op, b in OPS.items() for r in tables.rows(op, fam)
            if (r[f["num_q_heads"]], r[f["num_kv_heads"]], r[f["head_size"]], r[f["window"]]) in shapes
            and r[f["max_query_len"]] in SPEC_M and r[f["page_size"]] in pages]
    bad = 0
    for batched, r in rows:
        fl = dict(zip(R.DECODE_CONFIG_FIELDS, r))
        dt = "bf16" if fl["dtype"] else "fp16"
        fl["dtype"] = torch.bfloat16 if fl["dtype"] else torch.float16
        v = R.KernelVariant(**fl, layout=R.KVLayout.HND, batched=batched)
        mod = jit.load(v)
        err = float("inf") if mod is None else (tune.check_batch if batched else tune.check)(mod, v)
        if not err <= tune.RTOL[dt]:
            bad += 1
            print(f"   FAIL {v.name}: {jit.failure(v) or f'error {err:.2e}'}")
    print(f"check: {len(rows) - bad}/{len(rows)} rows correct")
    return bad == 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--families", nargs="+", default=list(FAMILIES), choices=FAMILIES)
    p.add_argument("--shapes", nargs="+", help="as plan.py --shapes (default: plan.py's)")
    p.add_argument("--block-sizes", nargs="+", type=int, default=[16, 32])
    p.add_argument("--check", action="store_true",
                   help="check the added rows of this GPU's family for correctness (needs that GPU)")
    a = p.parse_args()
    import plan
    import tables

    shapes = plan.SHAPES
    if a.shapes:
        shapes = [(int(x[0]), int(x[1]), int(x[2]), int(x[3].lstrip("w")) if len(x) > 3 else 0)
                  for x in (s.split("/") for s in a.shapes)]
    for fam in a.families:
        seed(fam, shapes, a.block_sizes)
    if a.check:
        fam = tables.family()
        if fam not in a.families:
            raise SystemExit(f"--check: this GPU is {fam}, not among --families")
        if not check(fam, set(shapes), a.block_sizes):
            sys.exit(1)


if __name__ == "__main__":
    main()
