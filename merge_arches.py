#!/usr/bin/env python3
"""Combine the Glimmer campaign of every GPU family into one set of tables.

Run in a clean clone of this workspace (tables as shipped), on any machine with
the vLLM Python environment (no GPU needed):

    git clone /path/to/rdna_glimmer merged && cd merged
    python3 merge_arches.py exports/glimmer_Gfx1100_*.tar.gz \
        exports/glimmer_Gfx1201_*.tar.gz exports/glimmer_Gfx1151_*.tar.gz

For each export it applies the decisions to that family's tables (prefill,
decode, decode_batch, then prefill_batch, which names the applied prefill rows),
at pages 16 and 32, and seed_spec.py gives every family untuned M 2..8 decode
rows (spec decode is not tuned). Then gfx1150's tables (no gfx1150 to tune on) get copies of
gfx1151's new rows, which are compiled for gfx1150 as a check. Finally the
tables are checked the way tests/kernels/attention/test_rocm_rdna_hip.py checks
them (every family serves the same shapes; every prefill-batch cell names an
existing prefill row). Then: ./install_tables.sh <vLLM tree>, rebuild, test.
"""

import argparse
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "benchmarks/kernels/rocm_rdna_hip_attn/tools"
TUNE = TOOLS / "tune.py"
STAGES = ("prefill", "decode", "decode_batch", "prefill_batch")
PAGES = ("16", "32")
FAMILIES = ("Gfx1151", "Gfx1150", "Gfx1201", "Gfx1100")
OPS = ("rdna_decode_configs", "rdna_decode_batch_configs", "rdna_prefill_configs", "rdna_prefill_batch_configs")
# Leading fields that make an entry's shape, as the CI test compares them.
SHAPE_FIELDS = {"rdna_decode_configs": 7, "rdna_decode_batch_configs": 7,
                "rdna_prefill_configs": 6, "rdna_prefill_batch_configs": 5}


def run(cmd, env=None):
    print("$ " + " ".join(map(str, cmd)), flush=True)
    r = subprocess.run(list(map(str, cmd)), cwd=ROOT, env=env, capture_output=True, text=True)
    out = "\n".join(x for x in (r.stdout + r.stderr).splitlines() if "dlpack" not in x and "warn" not in x.lower())
    print(out)
    if r.returncode:
        raise SystemExit(f"failed: {cmd}")
    return out


def sys_path():
    sys.path.insert(0, str(TOOLS))
    sys.path.insert(0, str(ROOT / "benchmarks/attention_benchmarks"))


def campaign_shapes(decisions: list[dict]) -> set[tuple[int, int, int, int]]:
    return {(d["hq"], d["hkv"], d["d"], d["window"]) for d in decisions}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("exports", nargs="+")
    p.add_argument("--force", action="store_true", help="merge into a workspace whose tables were changed")
    a = p.parse_args()
    st = subprocess.run(["git", "-c", "safe.directory=*", "status", "--porcelain", "--", "csrc/rocm"],
                        cwd=ROOT, capture_output=True, text=True)
    if st.returncode:
        print(f"WARN cannot check csrc/rocm with git ({st.stderr.strip()[:200]})")
    elif st.stdout.strip() and not a.force:
        raise SystemExit("csrc/rocm has changes; merge in a clean clone (see the docstring) or pass --force")

    merged = ROOT / "runs" / "merge"
    merged.mkdir(parents=True, exist_ok=True)
    all_decisions: list[dict] = []
    per_family: dict[str, dict[str, Path]] = {}
    for exp in a.exports:
        dest = merged / Path(exp).name.removesuffix(".tar.gz")
        with tarfile.open(exp) as t:
            t.extractall(dest, filter="data")
        fams = set()
        files = {}
        for st in STAGES:
            f = dest / "runs" / st / "decisions.jsonl"
            if f.exists() and f.read_text().strip():
                decs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
                fams |= {d.get("family") for d in decs}
                all_decisions += decs
                files[st] = f
        if len(fams) != 1:
            raise SystemExit(f"{exp}: decisions of families {fams}, expected one")
        fam = fams.pop()
        if fam in per_family:
            raise SystemExit(f"two exports for {fam}")
        missing = [s for s in STAGES if s not in files]
        if missing:
            print(f"WARN {exp}: no {missing} decisions; those rows stay absent for {fam}")
        per_family[fam] = files
        print(f"== {exp}: {fam}, stages {list(files)}")

    shapes = campaign_shapes(all_decisions)
    shape_args = ["--shapes", *(f"{hq}/{hkv}/{d}/w{w}" for hq, hkv, d, w in sorted(shapes))]
    # Apply, per family, reading that family's tables (RDNA_TABLES_FAMILY).
    for fam, files in per_family.items():
        env = dict(os.environ, RDNA_TABLES="headers", RDNA_TABLES_FAMILY=fam, PYTHONDONTWRITEBYTECODE="1")
        # M 2..8 decisions measured against seed_spec.py's placeholders (their
        # "current" row) apply only on top of those placeholders.
        if any(d.get("current") is not None and d["m"] > 1
               for st in ("decode", "decode_batch") if st in files
               for d in map(json.loads, files[st].read_text().splitlines())):
            run([sys.executable, ROOT / "seed_spec.py", "--families", fam, *shape_args], env=env)
        for st in STAGES:
            if st in files:
                out = run([sys.executable, TUNE, "--apply", files[st], "--block-sizes", *PAGES], env=env)
                if "refused" in out:
                    raise SystemExit(f"{fam} {st}: decisions refused (see above)")

    print(f"campaign shapes (hq, hkv, d, window): {sorted(shapes)}")
    # Untuned M 2..8 rows wherever a campaign left them (gfx1150's are copied below).
    run([sys.executable, ROOT / "seed_spec.py", "--families", *FAMILIES, *shape_args],
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    sys_path()
    os.environ["RDNA_TABLES"] = "headers"
    import tables
    import tune
    import vllm.v1.attention.ops.rocm_rdna_hip as R

    fields = {"rdna_decode_configs": R.DECODE_CONFIG_FIELDS, "rdna_decode_batch_configs": R.DECODE_CONFIG_FIELDS,
              "rdna_prefill_configs": R.PREFILL_CONFIG_FIELDS, "rdna_prefill_batch_configs": R.PREFILL_BATCH_CONFIG_FIELDS}
    headers = {op: ROOT / "csrc/rocm" / f"{op}.h" for op in OPS}

    def shape_of(op, r):
        f = dict(zip(fields[op], r))
        return (f["num_q_heads"], f["num_kv_heads"], f["head_size"], f["window"])

    # gfx1150: copies of gfx1151's rows for the campaign's shapes.
    if "Gfx1150" not in per_family:
        copied = []
        for op in OPS:
            src = [r for r in tables.rows(op, "Gfx1151") if shape_of(op, r) in shapes]
            lines, have = tune.read_configs(headers[op], "Gfx1150", fields[op])
            have = [r for r in have if shape_of(op, r) not in shapes]
            tune.write_configs(headers[op], lines, have + src, fields[op], "Gfx1150")
            copied.append(f"{op}: {len(src)}")
        print("gfx1150 rows copied from gfx1151 (untuned): " + ", ".join(copied))
        # Compile them for gfx1150.
        os.environ["RDNA_JIT_ARCH"] = "gfx1150"
        os.environ["RDNA_TABLES_FAMILY"] = "Gfx1150"
        import jit

        jit.install()
        variants = []
        for batched, op in ((0, "rdna_decode_configs"), (1, "rdna_decode_batch_configs")):
            for r in tables.rows(op, "Gfx1150"):
                f = dict(zip(R.DECODE_CONFIG_FIELDS, r))
                if shape_of(op, r) in shapes:
                    f["dtype"] = R.torch.bfloat16 if f["dtype"] else R.torch.float16
                    variants.append(R.KernelVariant(**f, layout=R.KVLayout.HND, batched=batched))
        for r in tables.rows("rdna_prefill_configs", "Gfx1150"):
            f = dict(zip(R.PREFILL_CONFIG_FIELDS, r))
            if shape_of("rdna_prefill_configs", r) in shapes:
                f["dtype"] = R.torch.bfloat16 if f["dtype"] else R.torch.float16
                variants.append(R.PrefillVariant(**f))
        bad = []
        for v in dict.fromkeys(variants):
            try:
                jit._build(v)
            except Exception as e:  # noqa: BLE001
                bad.append((v.name, str(e)[-300:]))
        print(f"gfx1150 compile check: {len(variants) - len(bad)}/{len(variants)} builds compile")
        for name, err in bad:
            print(f"   FAIL {name}: {err}")
        if bad:
            raise SystemExit("gfx1150 builds fail to compile")

    # The CI test's checks.
    ok = True
    for op in OPS:
        n = SHAPE_FIELDS[op]
        sets = {fam: {tuple(r[:n]) for r in tables.rows(op, fam)} for fam in FAMILIES}
        same = all(sets[f] == sets["Gfx1151"] for f in FAMILIES)
        print(f"{op}: every family serves the same shapes: {same}")
        if not same:
            ok = False
            for f in FAMILIES:
                extra, miss = sets[f] - sets["Gfx1151"], sets["Gfx1151"] - sets[f]
                if extra or miss:
                    print(f"   {f}: extra {sorted(extra)[:4]} missing {sorted(miss)[:4]}")
    for fam in FAMILIES:
        pre = {}
        for r in tables.rows("rdna_prefill_configs", fam):
            f = dict(zip(R.PREFILL_CONFIG_FIELDS, r))
            pre.setdefault((f["num_q_heads"], f["num_kv_heads"], f["head_size"], f["page_size"], f["window"]), set()).add(f["min_query_len"])
        for r in tables.rows("rdna_prefill_batch_configs", fam):
            f = dict(zip(R.PREFILL_BATCH_CONFIG_FIELDS, r))
            key = (f["num_q_heads"], f["num_kv_heads"], f["head_size"], f["page_size"], f["window"])
            if f["min_query_len"] not in pre.get(key, set()):
                ok = False
                print(f"   {fam}: prefill-batch cell {key} names prefill row {f['min_query_len']}, which does not exist")
    print("tables consistent" if ok else "tables INCONSISTENT (see above)")
    print("next: ./install_tables.sh <vLLM tree>, rebuild vLLM, run its tests and the e2e (GLIMMER.md)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
