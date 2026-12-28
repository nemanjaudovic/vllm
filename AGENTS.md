# Agent guide: tune ROCM_RDNA_ATTN's tables for gfx1100

You are running a multi-day GPU tuning campaign on a machine with 8 gfx1100 GPUs
(Radeon PRO W7900 / RX 7900 XTX class, 96 CUs). Read `TUNING.md` once in full; this
file is the operating procedure and the rules. Report to the user at each
checkpoint marked **REPORT**.

## Background (why this exists)

vLLM's `ROCM_RDNA_ATTN` attention backend (HIP decode and prefill kernels) picks
its launch configuration from compile-time tables in `csrc/rocm/rdna_*_configs.h`,
one set per GPU family. PR #69877 added gfx1100, but only tuned gfx1100's
single-sequence decode rows at M=1, on a 70-CU W7800; every other gfx1100 row is a
copy of gfx1151's (a 40-CU laptop APU). On a W7900 that leaves speculative
decoding at M=2..4 with long contexts at 0.49-0.70x of `TRITON_ATTN`. This
campaign tunes all four tables (decode, batched decode, prefill, prefill batch) on
the actual 96-CU hardware, with the tuner from ROCm/vllm's `gfx11` branch ported to
upstream's kernel (`benchmarks/kernels/rocm_rdna_hip_attn/tools/`). The user
built vLLM (main + PR #69877) for gfx1100 on this machine.

## Rules

1. **GPUs are exclusive.** Nothing else may run on them during a stage (timings
   decide the tables). Before starting workers, check `rocm-smi --showuse` /
   `amd-smi` shows them idle and no other user processes hold them; if they are
   busy, stop and ask the user.
2. **Never rebuild or reinstall vLLM while workers run.** Stop them first:
   `touch runs/STOP` (each GPU finishes its job) and wait for `worker.py` to exit.
3. **Apply decisions before rebuilding**, against the build they were measured on
   (`--apply` refuses rows that changed since). Apply, then `install_tables.sh`,
   then rebuild.
4. **Do not change the search space mid-stage**: no edits to `tune.py`'s grid and
   no change of `RDNA_TUNE_WIDE` / `RDNA_TUNE_MAX_WG` once a stage has started
   (resuming reuses points by knob set). Default: leave both unset.
5. **Do not run `sync_from_tree.py` once any decision exists** (it refuses unless
   `--force`); decisions record a digest of the kernel sources.
6. **Never delete `runs/`** (points and decisions are the campaign's state). The
   JIT cache (`$VLLM_CACHE_ROOT/rdna_jit`, default `~/.cache/vllm/rdna_jit`) may be
   deleted between stages if disk runs low.
7. Do not modify the kernels (`csrc/rocm/*.cu`, `*.cuh`, `rdna_attn_launch.h`), do
   not commit or push to any vLLM repository, and do not open PRs. Edits to this
   workspace's tools are allowed only to fix a breakage (see Troubleshooting);
   commit each fix to this directory's git with a message saying why, and tell the
   user.
8. Run everything inside the Python environment (container) that has the user's
   vLLM. Long commands go in tmux/screen.

## Procedure

### 0. Setup checks (~15 min)

```bash
cd rdna_tune
python3 preflight.py                     # GPU 0; all lines must be "ok"
```

- `kernel sources ... differ`: the user's vLLM has a different RDNA kernel than
  this package was prepared on. Run `python3 sync_from_tree.py <vllm tree>`, then
  preflight again. If preflight still fails, stop and **REPORT**.
- `_C has no RDNA tables`: vLLM was not built for gfx1100 or lacks PR #69877.
  **REPORT** (the user builds vLLM).
- Note how vLLM was built/installed (editable path, build command) from the user
  or the environment; you will need to rebuild it in steps 2 and 4. `TUNING.md`
  ("Rebuilding vLLM") has the commands; prefer the user's own if they gave one.

```bash
python3 smoke.py --gpu 0                 # ~10 min, must print "smoke passed"
python3 plan.py                          # writes runs/*/jobs.txt
```

**REPORT**: preflight and smoke output (GPU model, multi_processor_count, vLLM
version), and the plan (33 shapes, job counts).

### 1. Prefill stage (~1.5 h on 8 GPUs)

```bash
python3 worker.py --stages prefill --gpus 0-7      # in tmux
python3 worker.py --status                          # from another shell
```

When done: `python3 collect.py prefill`. **REPORT** the summary (steps changed per
shape, speedup vs TRITON_ATTN) and any failed jobs.

### 2. Apply prefill, rebuild (~30-60 min)

```bash
python3 benchmarks/kernels/rocm_rdna_hip_attn/tools/tune.py \
    --apply runs/prefill/decisions.jsonl --block-sizes 16
git add -A && git commit -m "apply prefill decisions"
./install_tables.sh <vllm tree>
# rebuild vLLM (TUNING.md, "Rebuilding vLLM")
python3 preflight.py                      # the installed tables now differ in
                                          # prefill rows; must still pass
```

Every decision should print its rows; a "refused" line means the installed
build is not the one it was measured on: stop and **REPORT**. Expected after this
rebuild: `test_prefill_batch_configs_are_well_formed` fails until step 4 (old
prefill-batch cells name prefill rows that no longer exist); do not "fix" it.

### 3. Prefill batch, decode, batched decode (~2.5 days on 8 GPUs)

```bash
python3 worker.py --stages prefill_batch decode decode_batch --gpus 0-7
```

Check `python3 worker.py --status` a few times a day: it prints done/running/
failed per stage and GPU-hours left. **REPORT** once a day (progress, ETA, failed
jobs) and when the user asks. The user may need the GPUs at times: `touch
runs/STOP`, wait for the workers to exit, and later restart the same command; no
work is lost beyond the jobs in flight, which resume from their recorded points.

### 4. Apply the rest, rebuild

After all three stages are done (or when the user asks for an intermediate
result; partial application is fine):

```bash
touch runs/STOP                            # if workers still run; wait for exit
python3 collect.py prefill_batch decode decode_batch
for s in prefill_batch decode decode_batch; do
  python3 benchmarks/kernels/rocm_rdna_hip_attn/tools/tune.py \
      --apply runs/$s/decisions.jsonl --block-sizes 16
done
git add -A && git commit -m "apply prefill_batch, decode, decode_batch decisions"
./install_tables.sh <vllm tree>
# rebuild vLLM
```

### 5. Validate

In the vLLM tree: `pytest -q tests/kernels/attention/test_rocm_rdna_hip.py` (all
must pass now, including the family-coverage and prefill-batch tests). Then,
here, for a few representative shapes (32/8/128, 16/2/128, 16/4/256, 8/4/256
w1024):

```bash
T=benchmarks/kernels/rocm_rdna_hip_attn/tools
python3 $T/matrix.py --hq 32 --hkv 8 --head-dim 128 --m 1 2 3 4 5 6 7 8 \
    --baselines TRITON_ATTN > runs/matrix_32_8_128.md
python3 $T/matrix.py --hq 32 --hkv 8 --head-dim 128 \
    --batch decode prefill-batch mixed --compare > runs/batches_32_8_128.md
```

The `path` column must read `kernel` or `prefill` (not `triton`). Look
especially at mixed batches: prefill-batch cells are tuned on uniform batches; if
a shape's mixed batches got slower than before tuning, tell the user which cells.

**REPORT**: the final summary: per stage, accepted/total and gains; validation
results; anything refused, failed or skipped; where the tuned tables are
(`csrc/rocm/rdna_*_configs.h`, `git log` here) and that `install_tables.sh`
installs them into a vLLM tree.

## Troubleshooting

- **A job failed** (`worker.py --status` lists it): read
  `runs/<stage>/logs/<job>.log`. A transient error: delete
  `runs/<stage>/state/<job>.json` and rerun the worker (it resumes). The same
  error in many jobs right away usually means an API mismatch between the tools
  and this vLLM (e.g. a `TypeError` about an unexpected keyword in
  `attention_benchmarks`): fix the workspace tool minimally (rule 7), rerun
  `smoke.py`, then resume.
- **GPU hang**: tune.py records the hung point and exits 75; the worker retries
  the job up to 8 times. If a GPU hangs repeatedly or disappears, stop that GPU's
  work (restart the worker without it in `--gpus`) and **REPORT**.
- **Points with status "wrong"** are candidates that fail the correctness check;
  they are recorded and skipped. That is normal. "error" on every point of a job
  is not.
- **Out of memory** on very large batch specs: recorded per point; fine unless a
  whole job fails.
- **Disk full**: delete the JIT cache directory (rule 6), never `runs/`.
- **Stale locks after a crash/reboot**: the worker clears locks of dead processes
  on start; `runs/<stage>/state/*.lock` of a live worker must not be removed.
- **`--apply` "refused, measured on another kernel source"**: the kernel sources
  changed after tuning; do not work around it, **REPORT**.
