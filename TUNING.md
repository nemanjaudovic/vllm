# gfx1100 tuning of ROCM_RDNA_ATTN's tables

Tunes all four RDNA attention tables (decode, batched decode, prefill, prefill
batch) for gfx1100 (Radeon PRO W7900 / RX 7900 XTX, 96 CUs) on top of vLLM main +
PR #69877. PR #69877 only tuned gfx1100's single-sequence decode rows at M=1 (on a
70-CU W7800); the other 588 decode rows and all three other tables are copies of
gfx1151's (a 40-CU APU).

## What is in here

| Path | What |
|---|---|
| `benchmarks/kernels/rocm_rdna_hip_attn/tools/` | The tuner from ROCm/vllm `gfx11` (tune.py, jit.py, matrix.py, utils.py), ported to upstream's kernel (see "Changes to the fork's tuner") |
| `benchmarks/attention_benchmarks/` | The fork's benchmark harness (tune.py times through it), with two fixes for upstream vLLM |
| `csrc/rocm/` | PR #69877's RDNA kernel sources (the tuner JIT-compiles these) and config tables, plus gfx1100's own decode_batch, prefill and prefill_batch tables (copies of gfx1151's to start). `--apply` writes into these |
| `patches/gfx1100_own_tables.patch` | The same table/registry/test change as a patch for a vLLM tree (PR #69877) |
| `plan.py` | Writes the job lists, `runs/<stage>/jobs.txt` |
| `worker.py` | Runs the jobs, one tune.py per GPU, resumable; `--status` |
| `collect.py` | Merges a stage's decisions into `runs/<stage>/decisions.jsonl` and summarizes |
| `install_tables.sh` | Copies the tables into a vLLM tree (and widens the coverage test) |
| `preflight.py` | Checks the machine |
| `sync_from_tree.py` | Re-syncs `csrc/rocm` from the installed vLLM tree when its kernel differs (before any tuning) |
| `smoke.py` | A few points of every tuning mode (~10 min) before the long stages |
| `AGENTS.md` | Instructions for an agent running the campaign |

Git history: `git log` (baseline = unmodified fork tools + PR #69877 sources;
each later commit is one adaptation).

## Setup on the tuning machine

1. Build vLLM (main + PR #69877) for gfx1100 (`PYTORCH_ROCM_ARCH=gfx1100`) as an
   editable install, so `csrc/` sits next to the installed `vllm/` package. The
   package here was prepared against main `d9a012ef08` + PR #69877; a newer main or
   a rebased PR is fine as long as the RDNA kernel sources are what the workspace
   compiles: preflight compares them, and if they differ, run
   `python3 sync_from_tree.py /path/to/vllm` (before any tuning) and preflight
   again. `patches/gfx1100_own_tables.patch` need not be applied before tuning
   (gfx1100's tables start as gfx1151's values either way); `install_tables.sh`
   installs the tables when results are applied.
2. Copy this directory to the machine (e.g. next to the vLLM tree) and, inside the
   Python environment that has that vLLM:

   ```bash
   cd rdna_tune
   python3 preflight.py                 # all lines "ok"
   python3 smoke.py                     # ~10 min, a few points of every mode
   python3 plan.py                      # writes runs/*/jobs.txt
   ```

3. Nothing else may run on the GPUs while tuning (timings decide the tables).
   ~30 KB of JIT cache per compiled candidate goes to `$VLLM_CACHE_ROOT/rdna_jit`
   (default `~/.cache/vllm`); the full decode grids compile ~900k candidates, so
   keep ~40 GB free there (it is safe to delete between stages).

Run the workers in tmux/screen. They are resumable: stop with `touch runs/STOP`
(each GPU finishes its current job) or Ctrl-C (the job in flight restarts from its
recorded points), and restart with the same command.

## The stages, in order

### 1. Prefill (~1.5 h on 8 GPUs)

```bash
python3 worker.py --stages prefill --gpus 0-7
python3 worker.py --status
python3 collect.py prefill
```

Per shape, every prefill knob set (48-240 of them) at every step of M (16..8192)
after 0, 1k and 16k cached tokens, then an interleaved A/B; a step's winner may
lose at most 2% to the current row at any cell.

### 2. Apply prefill, rebuild

```bash
python3 benchmarks/kernels/rocm_rdna_hip_attn/tools/tune.py \
    --apply runs/prefill/decisions.jsonl --block-sizes 16
./install_tables.sh /path/to/vllm
# rebuild vLLM (see below)
```

`--apply` must run against the vLLM build the decisions were measured on (it
refuses rows that changed since), so apply **before** rebuilding. It writes only
the `kGfx1100*` tables. After this rebuild, `test_prefill_batch_configs_are_well_formed`
fails until stage 3 is applied (the old batch cells name prefill rows that no
longer exist; at runtime such a cell falls back to choosing by token count).

### 3. Prefill batch, decode, batched decode (~2.5 days on 8 GPUs)

```bash
python3 worker.py --stages prefill_batch decode decode_batch --gpus 0-7
```

- `prefill_batch` (33 jobs, short): per (mean query tokens, mean keys) cell, which
  prefill row and head group. Tuned on uniform batches; mixed batches use the same
  cells (with decodes on a side stream), so check them in step 5.
- `decode` (264 jobs = 33 shapes x M 1..8; M 2..8 first): single-sequence decode,
  every knob set at contexts 128..32k, then A/B against the current row; accepted
  only above a 1% weighted gain and within a per-context loss limit. fp16 is
  tuned, bf16 gets the same knobs.
- `decode_batch` (264 jobs): the batched build over 10 batch specs
  (2..64 sequences, plus 1x32k + 15x1k).

Estimates (measured on a W7900: 1.4 s per decode point, 2.3 s per batched point,
~2.5 s per prefill point, plus ~1-6 min of A/B per job):

| Stage | Jobs | Points | GPU-hours | 8 GPUs |
|---|---:|---:|---:|---:|
| prefill | 33 | ~6.6k | ~9 | ~1.2 h |
| prefill_batch | 33 | - | ~0.5 | < 10 min |
| decode | 264 | ~451k | ~180 | ~23 h |
| decode_batch | 264 | ~444k | ~290 | ~37 h |

Jobs vary a lot (up to ~4000 points for D=128 at M=8), and D=256/512 points are
slower than the measured D=128 ones. `python3 worker.py --status` prints the
running average and GPU-hours left.

Smaller search space if needed: `RDNA_TUNE_MAX_WG=192` (~20% fewer points) or
`RDNA_TUNE_WIDE=0 RDNA_TUNE_MAX_WG=64` (the fork's APU grid, ~60% fewer, but it
cannot try the 8-32 KV segments a 96-CU GPU wants). Set them for the worker; they
must stay the same for a stage (resuming reuses points by knob set).

### 4. Apply the rest, rebuild

Stop the workers first if any still run (`touch runs/STOP`).

```bash
python3 collect.py prefill_batch decode decode_batch
for s in prefill_batch decode decode_batch; do
  python3 benchmarks/kernels/rocm_rdna_hip_attn/tools/tune.py \
      --apply runs/$s/decisions.jsonl --block-sizes 16
done
./install_tables.sh /path/to/vllm
# rebuild vLLM
```

Partial application is fine (e.g. after the first nights): `--apply` checks every
decision against the row it was measured against, and a later apply of the
remaining decisions still works because their rows did not change. Never rebuild
while workers run.

### 5. Validate

```bash
pytest -q tests/kernels/attention/test_rocm_rdna_hip.py          # in the vLLM tree
python3 benchmarks/kernels/rocm_rdna_hip_attn/tools/matrix.py \
    --hq 32 --hkv 8 --head-dim 128 --m 1 2 3 4 5 6 7 8 --baselines TRITON_ATTN
python3 benchmarks/kernels/rocm_rdna_hip_attn/tools/matrix.py \
    --hq 32 --hkv 8 --head-dim 128 --batch decode prefill-batch mixed --compare
```

and rerun the ROCM_RDNA_ATTN vs TRITON_ATTN A/B sweep (`rdna_ab_pr69877`, dense
preset) to compare against the pre-tuning results (median geomean 1.91x; weakest:
spec decode M=2-4 at >= 16k context, 0.49-0.70x). For mixed batches, keep a
prefill-batch cell's old value wherever the new one regresses mixed.

## Rebuilding vLLM

The RDNA kernels are compiled into `_C` (one unit per kernel, head dim and dtype,
each including every table), so a table change recompiles ~30 units. With a
persistent CMake build directory and ccache:

```bash
cd /path/to/vllm
export PYTORCH_ROCM_ARCH=gfx1100
cmake -G Ninja -S . -B build -DVLLM_TARGET_DEVICE=rocm \
  -DVLLM_PYTHON_EXECUTABLE=$(which python3) -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$PWD -DCMAKE_HIP_COMPILER_LAUNCHER=ccache
cmake --build build --target _C -j$(nproc)
cmake --install build --component _C
```

(or `VLLM_TARGET_DEVICE=rocm pip install -e . --no-build-isolation --no-deps`,
slower).

## Changes to the fork's tuner

The tuner lives in ROCm/vllm (`gfx11` branch); its kernels have moved on from
upstream's, so it was adapted to PR #69877's kernel:

- `tune.py`: `gfx1100` family (`--apply` writes `kGfx1100*` tables); wider decode
  search for 96 CUs: `max_segments` up to 32 and up to 384 workgroups (the fork's
  grid stops at 8 segments / 64 workgroups, sized for a 40-CU APU); prefill and
  prefill-batch `--apply` without the fork-only `causal` field.
- `jit.py`: builds pass the `Arch` template argument upstream's
  `launch_decode`/`launch_prefill` require (`Arch::kGfx1100`); it counts its own
  launches to tell which kernel ran (upstream's impl has no `prefill_calls`).
- `utils.py`: approximate W7900 roofline peaks (they only scale %-of-roofline and
  the pre-A/B ranking); no `row_tiles` prefill knob (fork-only).
- `attention_benchmarks`: the fork's harness (working-set sized layers, sliding
  windows); `AttentionSpec` built without `sliding_window` (upstream's has none;
  the window reaches the kernel through the impl); `MockLayer.use_mm_prefix`.

The fork's prefill launch struct has four extra trailing fields (non-causal
encoder builds); upstream's kernel never reads them, so the struct is passed
unchanged.
