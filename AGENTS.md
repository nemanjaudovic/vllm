# Agent guide: Muse Glimmer and Mistral Small (TP4) rows for ROCM_RDNA_ATTN

You are running one machine's part of a tuning campaign that adds the table rows
vLLM's `ROCM_RDNA_ATTN` attention backend needs for Muse Glimmer and Mistral
Small at tensor parallel 4 (shapes 8/1/128 window 0 and window 2048, and 8/2/128
window 0; pages 16 and 32). Prefill, prefill batches and decode at M=1 are
tuned; spec-decode rows (M 2..8) get untuned knobs from `seed_spec.py`. The same
package runs on a gfx1100, a gfx1201 and a gfx1151 machine; the results are
merged afterwards. Read `GLIMMER.md` once in full; this file is the procedure and
the rules. Report to the user at every **REPORT**.

## Rules

1. **GPUs are exclusive** during tuning and the A/B: check `rocm-smi --showuse` /
   `amd-smi` and running processes first; use only the GPUs the user gave you; if
   they are busy, stop and ask. On a shared machine HIP device indices may not
   match rocm-smi's: map them by PCI bus before deciding a GPU is free.
2. **Do not rebuild or reinstall vLLM** during this campaign (not needed: the
   scripts read tables from this workspace and run JIT builds). The rebuild
   happens once, after `merge_arches.py`, and only when the user says so.
3. **Do not change the search space mid-stage** (`RDNA_TUNE_WIDE`,
   `RDNA_TUNE_MAX_WG`, `tune.py`'s grids): resumed jobs reuse points by knob set.
   `worker.py` picks them per GPU family; leave them unset.
4. **Never delete `runs/`**. The JIT cache (`$VLLM_CACHE_ROOT/rdna_jit`) may be
   deleted between stages if disk runs low.
5. Do not modify the kernels (`csrc/rocm/*.cu`, `*.cuh`, `rdna_attn_launch.h`):
   every machine must tune the same kernel, or the merge refuses the results. Do
   not commit or push to vLLM repositories or open PRs. Edits to this
   workspace's tools only to fix a breakage; commit each to this directory's git
   with the reason, and tell the user.
6. Export `RDNA_TABLES=headers` in any shell where you run `tune.py` or
   `matrix.py` by hand.

## Procedure (one machine)

### 0. Checks (~20 min)

```bash
cd rdna_glimmer
export RDNA_TABLES=headers
python3 preflight.py          # all "ok"
python3 smoke.py --gpu <one of your GPUs>    # "smoke passed"
python3 plan.py
```

- `kernel sources ... differ`: this machine's vLLM is not main `d9a012ef08` +
  PR #69877 (`patches/vllm_pr69877_on_d9a012ef08.patch`). **REPORT**; do not
  change `csrc/rocm` to match it.
- `_C has no RDNA tables for this GPU`: vLLM was not built for this arch.
  **REPORT**.

**REPORT**: preflight and smoke output, the plan.

### 1. Prefill, decode, batched decode

```bash
python3 worker.py --stages prefill decode decode_batch --gpus <gpus>   # tmux
python3 worker.py --status
```

**REPORT** progress daily and at the end (`worker.py --status`, failed jobs).

### 2. Apply prefill, prefill batch

```bash
python3 collect.py prefill
python3 benchmarks/kernels/rocm_rdna_hip_attn/tools/tune.py \
    --apply runs/prefill/decisions.jsonl --block-sizes 16 32
python3 worker.py --stages prefill_batch --gpus <gpus>
```

### 3. Apply the rest, A/B, export

```bash
python3 collect.py decode decode_batch prefill_batch
for s in decode decode_batch prefill_batch; do
  python3 benchmarks/kernels/rocm_rdna_hip_attn/tools/tune.py \
      --apply runs/$s/decisions.jsonl --block-sizes 16 32
done
python3 seed_spec.py --families <Family> --check   # Gfx1100, Gfx1201 or Gfx1151; "N/N rows correct"
git add -A && git commit -m "<family>: apply Glimmer decisions"
GPUS="<gpus, space-separated>" ./run_ab.sh
./export_arch.sh
```

Every applied decision prints its rows; a "refused" line is an error: stop and
**REPORT**. In the A/B report (`ab_results/report_<arch>.md`), every cell's RDNA
path must be the kernel (no `rdna_fallback` for 8/1/128 or 8/2/128 except batches beyond
the 64 MiB decode scratch).

**REPORT**: `runs/collect_summary.txt`, the A/B report's summary (geomean by
region, worst cells), and the export's path. The user moves the export to the
merge machine.

### 4. Merge (on the machine the user names, after all exports exist)

Follow GLIMMER.md "After all arches". `merge_arches.py` must end with "tables
consistent". Rebuild vLLM and run the e2e (`e2e/commands.sh`) only when the user
says so.

## Troubleshooting

- **A job failed**: read `runs/<stage>/logs/<job>.log`. Transient: delete
  `runs/<stage>/state/<job>.json` and rerun the worker (it resumes). The same
  error in many jobs: probably an API mismatch between the tools and this vLLM;
  fix minimally (rule 5), rerun `smoke.py`, resume.
- **GPU hang**: tune.py records the point and exits 75; the worker retries up to
  8 times. Repeated hangs on one GPU: drop it from `--gpus`, **REPORT**.
- **Points "wrong"** (fail the correctness check) are normal and skipped; "error"
  on every point of a job is not.
- **Disk full**: delete the JIT cache, never `runs/`.
