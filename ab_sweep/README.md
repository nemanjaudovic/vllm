# ROCM_RDNA_ATTN vs TRITON_ATTN: attention-layer A/B sweep

A microbenchmark of vLLM's `ROCM_RDNA_ATTN` backend (HIP decode + prefill
kernels, vllm-project/vllm#63383 + #67445) against `TRITON_ATTN`, over every
shape the RDNA kernels are built for on the GPU it runs on. Target GPUs:
**gfx1201** (RX 9070 XT / R9700) and **gfx1100** (RX 7900 XTX / W7900; needs
the local gfx1100 patch to vLLM, see "Prerequisites").

The goal is one CSV per GPU arch with, for every cell, both backends' cold-cache
time, the speedup, and a numerics check, plus a markdown report.

## Files

| File | What |
|---|---|
| `rdna_ab_sweep.py` | The sweep. One process = one GPU. `--help` for every option. |
| `run_sweep.sh` | Runs it on several GPUs of one arch (sharded), restarts after crashes, writes the report. |
| `summarize.py` | CSV(s) → markdown report (geomeans by region, shape, M, context, batch; worst cells; numerics; fallbacks). |

## What a cell measures

A cell = one attention layer forward for one batch, on one shape
`(Hq, Hkv, D, window, page size, dtype)`:

- Both backends are driven through vLLM's **own** objects: each backend's
  metadata builder builds from the same `CommonAttentionMetadata`, then
  `impl.forward()` runs on the **same** Q, KV cache and output tensors (both
  backends use the packed `[num_blocks, Hkv, page, 2*D]` cache). So it times
  exactly what serving runs, including the RDNA backend's dispatch (decode
  kernel, prefill kernel, mixed decode+prefill on two streams, batched prefill
  plan) and Triton's 2D/3D choice.
- **Cold cache (default `--cold-mode rotate`)**: R copies of Q / KV cache /
  output with `R * footprint >= 512 MiB` (`--rotate-mb`), several times the
  L2 + Infinity Cache (gfx1201: 64 MiB, gfx1100: 96 MiB); call i uses copy
  `i % R`. `--cold-mode flush` instead zeroes a 512 MiB buffer between calls
  (untimed); `--cold-mode warm` reuses one copy (hot cache, reference only).
- **Many calls averaged**: each call is timed by its own HIP event pair;
  calls are pre-queued behind a GPU sleep (`torch.cuda._sleep`) so host launch
  overhead is not timed. Per backend at least `--min-calls` (100) calls and 2
  passes over the rotation, capped at `--max-seconds` (3 s) of GPU time but
  never fewer than `--floor-calls` (20). Calls are split in ABBA rounds
  (`--rounds 4`, alternating RDNA,Triton,Triton,RDNA) so drift (clocks, temperature) hits both backends equally.
  Mean, median, std and min are recorded; speedup = Triton / RDNA.
- **Block tables are shuffled** (random page order, as in a long-running
  server). `--contiguous-pages` for sequential pages.
- **Fallback detection**: before timing, one RDNA call is made; if the backend
  hands it to Triton (no build for that exact shape / M / page / window, scratch
  too small, ...), the cell is recorded as `rdna_fallback` with the backend's
  reason and not timed (`--time-fallback` to time it anyway).
- **Numerics**: both backends' outputs on copy 0 are compared
  (`max_abs_diff`; `numerics_ok` = within 2e-2 fp16 / 6e-2 bf16 and no NaN).
- Q, K, V are `randn`; the work model (TFLOP/s and GB/s columns) counts causal
  and window-limited keys, KV bytes actually needed, plus Q and O.

## Regions swept

The shapes come from the tables compiled into `_rocm_C` on the current GPU
(`rdna_decode_configs`, `rdna_decode_batch_configs`, `rdna_prefill_configs`,
`rdna_prefill_batch_configs`), so the sweep covers all GQA ratios, head dims
(64/96/128/256/512), sliding windows and page sizes the arch has builds for.
Batch notation: `[count]q<new tokens>[s<total seq len>]`, `k` = ×1024,
segments joined by `_` (e.g. `q1s32k_15q1s1k` = one decode at 32k context +
15 decodes at 1k).

| Region | What | quick | full |
|---|---|---|---|
| `decode_single` | 1 sequence, M=1 | S 512, 4k, 32k | S 128 … 32k (8 values) |
| `specdec_single` | 1 sequence, M=2..8 (spec decode / MTP verify) | M 2,4,8 | M 2..8 |
| `decode_batch` | B sequences, M=1 | 4×16k, 16×2k, 64×1k, 1×32k+15×1k | 12 (B, S) pairs from 2×32k to 128×1k, + uneven |
| `specdec_batch` | B sequences, M>1 | M 4 | M 2, 4, 8 |
| `prefill_single` | 1 sequence, M new tokens after a cached prefix | M 128, 1k, 8k × prefix 0, 16k | M 16 … 16k (11) × prefix 0, 4k, 16k |
| `prefill_batch` | several prefills / chunked prefills | 4 batches | 12 batches |
| `mixed` | decodes (first) + prefills in one forward | 3 batches | 8 batches (incl. M=2/4 spec decodes + prefill) |

Only combinations with builds are generated (e.g. decode M values the table
has). Sliding-window shapes get the same axes (contexts longer than the window
included). Run `--list` to see the exact cells.

## Prerequisites

1. A container with vLLM built from source **with the ROCM_RDNA_ATTN kernels
   for this GPU** (on our setup: `/host/vllm`, editable install, PR #67445
   applied). Check:
   ```bash
   python3 -c "import torch, vllm._rocm_C; print(len(torch.ops._rocm_C.rdna_decode_configs()))"
   ```
   must print a number > 0 on that GPU. On **gfx1100** that requires the local
   patch that adds gfx1100 to the CMake family list, the `Arch` enum/registry
   and the Python arch check; an unpatched build prints 0 and the sweep exits
   with "has no RDNA attention builds".
2. `numpy` and `torch` (already in the vLLM container). No model download:
   the sweep uses a config-only dummy model (`--hf-model <id or path>` if
   `ModelConfig` rejects it).
3. **Idle GPUs.** Nothing else may run on a GPU being measured. Do not run
   both archs' sweeps on GPUs that share a PCIe switch with a busy job if you
   can avoid it.

## How to run

Copy this directory into the container (e.g. under `/host`), then:

```bash
cd /host/rdna_ab_sweep

# 0) What will run (no GPU work besides reading the tables):
HIP_VISIBLE_DEVICES=0 python3 rdna_ab_sweep.py --preset full --list | tail -3

# 1) Smoke test on one GPU, ~1 minute: one shape, all regions (33 cells)
HIP_VISIBLE_DEVICES=0 python3 rdna_ab_sweep.py --preset quick --shapes 32/8/128 \
    --dtypes fp16 --out results/smoke.csv --no-resume
python3 summarize.py results/smoke.csv
#    Expect status "ok" for all 33 cells, numerics_ok=1, decode ~14-220 us.

# 2) THE RUN: everything, on all 8 GPUs (one process per GPU, cells sharded
#    8 ways, crash-restart + resume, report at the end). Run it detached:
mkdir -p results
nohup env GPUS="0 1 2 3 4 5 6 7" PRESET=full ./run_sweep.sh --dtypes fp16,bf16 \
    > results/run_full.log 2>&1 &
#    progress:  tail -f results/gfx1201_full_shard*of8.log
#    (shard logs print [n/total eta ...] per cell)
```

All 8 GPUs must be the same arch and idle (`rocm-smi --showuse` ~0 %).
`GPUS` defaults to `0 1 2 3 4 5 6 7`. If a run is interrupted, start the same
command again: finished cells are skipped. To change the GPU count, use a new
`OUTDIR` (shard files are per GPU count).

Do the same in the gfx1100 container / machine; files are named by arch
(`results/<arch>_<preset>_shard<i>of<n>.csv`), so results never mix.
`run_sweep.sh` writes `results/report_<arch>_<preset>.md` at the end; you can
also summarize any time, also on partial results:

```bash
python3 summarize.py results/gfx1201_full_shard*.csv -o results/report_gfx1201_full.md
python3 summarize.py results/gfx1201_full_shard*.csv --stat median   # medians
```

Useful filters (all combine): `--regions decode_single,decode_batch`,
`--shapes 32/8/128,16/2/256`, `--head-dims 128`, `--windows 0` (full causal
only) or `--windows 512,1024`, `--pages 16`, `--dtypes bf16`, `--limit N`.

**Duration.** `full` is every built shape × both dtypes: on gfx1201 that is
14,196 cells (check yours with `--list`). Cells take ~0.3 s (small decodes) to
~8 s (16k-token prefills, capped by `--max-seconds 3` per backend); measured
on gfx1201 the full sweep on 8 GPUs takes roughly 1.5–3 h. `quick` is ~5× fewer
cells. `--max-seconds 1.5` shortens the long cells.

**Resume / crashes.** The CSV is appended per cell; rerunning the same command
skips finished cells. If the process dies inside a cell (GPU fault), the next
start records that cell as `crashed` and continues (`run_sweep.sh` restarts
automatically). Tracebacks of `error` cells: `<out>.errors.log`.

## Output columns (CSV)

`arch, region, hq, hkv, d, window, page, dtype, spec, batch, max_q, max_kv,
total_q` identify the cell. `status` is `ok`, `rdna_fallback`, `skip_too_big`,
`oom`, `error` or `crashed`, with `reason`. `rdna_path` is the RDNA path that
served it (`decode`, `prefill`, `decode+prefill`). `copies`/`footprint_mb`:
rotation. `rdna_*_us` / `triton_*_us`: mean, median, std, min per call in µs.
`speedup_mean`, `speedup_median`: Triton / RDNA. `*_tflops`, `*_gbps`: from
the mean and the work model. `*_calls`: timed calls. `*_host_us`: host time
per call (not in the timing, for information). `max_abs_diff`,
`mean_abs_diff`, `nan`, `numerics_ok`.

## What to report back

For each arch: the report markdown, the CSVs, and in a few lines:
- overall geomean speedup and per-region geomeans (`By region` table);
- regions/shapes where RDNA is slower than Triton (`worst cells`);
- any `numerics_ok=0`, `nan=1`, `crashed`, `error` cells (with reasons);
- the `rdna_fallback` reasons and counts (expected for shapes/batches the
  tables don't cover; a large count on a region that should have builds is
  worth flagging);
- the exact vLLM commit + local patches, ROCm version, GPU model, and the
  command lines used.

## Caveats

- This times one attention layer, GPU time only, both backends in eager mode.
  In serving, decode runs inside CUDA graphs (no launch overhead for either
  backend); prefill / mixed run eagerly, where the RDNA backend's host work
  (plan) is not included here.
- Triton's decode 2D/3D (split) choice follows its metadata builder with the
  default vLLM config, as in serving.
- `--mem-frac 0.75` of free memory bounds the rotation; cells whose single copy
  does not fit are `skip_too_big`. Large-context × large-batch cells use fewer
  copies, but a copy is then far larger than the caches, so they stay cold.
- Do not edit vLLM or the kernels to make a cell pass; report it.
