#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize rdna_ab_sweep.py CSVs into a markdown report.

    python summarize.py results/gfx1201_*.csv -o results/report_gfx1201.md

Speedup = TRITON_ATTN time / ROCM_RDNA_ATTN time (> 1: RDNA faster), from the
per-cell mean (use --stat median for medians). Geomeans over the cells where
both backends ran with status ok.
"""

import argparse
import csv
import math
import sys
from collections import defaultdict

ORDER = ["decode_single", "specdec_single", "decode_batch", "specdec_batch",
         "prefill_single", "prefill_batch", "mixed"]


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def load(paths):
    rows, seen = [], {}
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                seen[(r.get("arch"), r["key"])] = r  # last row of a key wins
    rows = list(seen.values())
    return rows


def table(title, groups, stat, out, min_cells=1):
    out.append(f"\n### {title}\n")
    out.append("| group | cells | geomean | won | worst | best | "
               "RDNA GB/s (median) |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    for g, rs in groups:
        sp = [float(r[f"speedup_{stat}"]) for r in rs]
        if len(sp) < min_cells:
            continue
        gb = sorted(float(r["rdna_gbps"]) for r in rs)
        out.append(f"| {g} | {len(sp)} | {gmean(sp):.2f}x | "
                   f"{sum(s > 1 for s in sp)}/{len(sp)} | {min(sp):.2f}x | "
                   f"{max(sp):.2f}x | {gb[len(gb) // 2]:.0f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--stat", choices=("mean", "median"), default="mean")
    ap.add_argument("--worst", type=int, default=25)
    a = ap.parse_args()

    rows = load(a.csv)
    out = []
    for arch in sorted({r["arch"] for r in rows}):
        rs = [r for r in rows if r["arch"] == arch]
        ok = [r for r in rs if r["status"] == "ok"]
        out.append(f"# ROCM_RDNA_ATTN vs TRITON_ATTN on {arch}\n")
        st = defaultdict(int)
        for r in rs:
            st[r["status"]] += 1
        out.append("Cells by status: " + ", ".join(f"{k} {v}" for k, v in
                                                   sorted(st.items())))
        cold = sorted({r["cold_mode"] for r in ok})
        out.append(f"\nCold mode: {', '.join(cold)}. Speedup = Triton / RDNA "
                   f"({a.stat} per cell).")
        if not ok:
            continue
        sp = [float(r[f"speedup_{a.stat}"]) for r in ok]
        out.append(f"\n**All ok cells: {len(ok)}, geomean {gmean(sp):.2f}x, "
                   f"RDNA faster in {sum(s > 1 for s in sp)}, worst "
                   f"{min(sp):.2f}x, best {max(sp):.2f}x.**")
        bad = [r for r in ok if r["numerics_ok"] != "1"]
        if bad:
            out.append(f"\n**Numerics: {len(bad)} cells over tolerance "
                       "(see the list at the end).**")

        def grouped(keyf, rows=ok, order=None):
            g = defaultdict(list)
            for r in rows:
                g[keyf(r)].append(r)
            keys = order or sorted(g)
            return [(k, g[k]) for k in keys if k in g]

        table("By region", grouped(lambda r: r["region"], order=ORDER),
              a.stat, out)
        table("By region and dtype",
              grouped(lambda r: f"{r['region']} {r['dtype']}"), a.stat, out)
        table("By head dim", grouped(lambda r: f"D={r['d']}"), a.stat, out)
        table("By GQA ratio (Hq/Hkv)",
              grouped(lambda r: f"G={int(r['hq']) // int(r['hkv'])}"),
              a.stat, out)
        table("Sliding window vs full",
              grouped(lambda r: "SWA" if int(r["window"]) else "full"),
              a.stat, out)
        for region in ORDER:
            rr = [r for r in ok if r["region"] == region]
            if not rr:
                continue
            table(f"{region}: by shape", grouped(
                lambda r: f"{r['hq']}/{r['hkv']}/{r['d']}"
                          f"{' w' + r['window'] if int(r['window']) else ''}"
                          f" p{r['page']}", rr), a.stat, out)
            if region.endswith("_single") and region != "prefill_single":
                table(f"{region}: by M", grouped(
                    lambda r: f"M={int(r['max_q']):02d}", rr), a.stat, out)
                table(f"{region}: by context", grouped(
                    lambda r: f"S={int(r['max_kv']):06d}", rr), a.stat, out)
            else:
                table(f"{region}: by batch", grouped(
                    lambda r: r["spec"], rr), a.stat, out)
        worst = sorted(ok, key=lambda r: float(r[f"speedup_{a.stat}"]))
        out.append(f"\n### {a.worst} worst cells\n")
        out.append("| region | shape | dtype | batch | RDNA us | Triton us | "
                   "speedup |")
        out.append("|---|---|---|---|---:|---:|---:|")
        for r in worst[: a.worst]:
            out.append(f"| {r['region']} | {r['hq']}/{r['hkv']}/{r['d']} "
                       f"w{r['window']} p{r['page']} | {r['dtype']} | "
                       f"{r['spec']} | {float(r['rdna_' + a.stat + '_us']):.1f}"
                       f" | {float(r['triton_' + a.stat + '_us']):.1f} | "
                       f"{float(r['speedup_' + a.stat]):.2f}x |")
        if bad:
            out.append("\n### Numerics over tolerance\n")
            out.append("| region | shape | dtype | batch | max abs diff | nan |")
            out.append("|---|---|---|---|---:|---:|")
            for r in bad:
                out.append(f"| {r['region']} | {r['hq']}/{r['hkv']}/{r['d']} "
                           f"w{r['window']} p{r['page']} | {r['dtype']} | "
                           f"{r['spec']} | {r['max_abs_diff']} | {r['nan']} |")
        other = [r for r in rs if r["status"] not in ("ok",)]
        if other:
            out.append("\n### Not timed\n")
            reasons = defaultdict(int)
            for r in other:
                reasons[(r["status"], r.get("reason", "")[:120])] += 1
            out.append("| status | reason | cells |")
            out.append("|---|---|---:|")
            for (s, why), n in sorted(reasons.items(), key=lambda x: -x[1]):
                out.append(f"| {s} | {why} | {n} |")
        out.append("")
    text = "\n".join(out)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
        print(f"wrote {a.out}")
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
