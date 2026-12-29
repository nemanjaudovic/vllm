# Muse Glimmer and Mistral Small (TP4) rows for ROCM_RDNA_ATTN

Adds and tunes the table rows `ROCM_RDNA_ATTN` needs to run Muse Glimmer 1.0/1.5
30B and Mistral Small at tensor parallel 4, on every GPU family the backend supports.

- Model: 32 query heads, 2 KV heads, head dim 128; 13 full-attention layers and
  39 sliding-window layers (window 2048).
- Per TP4 rank: **8 query heads, 1 KV head (replicated), D=128**, so shapes
  **8/1/128 window 0** and **8/1/128 window 2048**. Neither is in any table today,
  so every Glimmer TP4 attention call falls back to Triton.
- Mistral Small 3.2 24B Instruct 2506 and Mistral Small 24B Instruct 2501 (both
  32 query heads, 8 KV heads, D=128, no sliding window) per TP4 rank:
  **8/2/128 window 0**, also in no table today.
- Tuned: prefill, prefill batches (mixed batches' prefill part) and decode at
  M 1..8 (M=1: pure decode and the decode part of mixed batches; M 2..8: spec
  decode), one sequence and batched. `seed_spec.py` fills any M 2..8 row a
  campaign leaves untuned with the knobs of an existing shape of the same GQA
  ratio (the CI test needs every shape to have M 1..8); those are slow at long
  context (0.12x Triton for 8/2/128 on gfx1100), so tune them.
- Pages: 16, and 32 for runs with the DFlash drafter (vLLM grows the target's KV
  page to match the drafter's: 8 vs 2 KV heads at TP4 gives 2x). Rows are tuned at
  page 16 and applied at 16 and 32. The drafter's own attention is non-causal
  and runs on Triton regardless.
- Families: gfx1100 (W7900), gfx1201 (RX 9070 XT class), gfx1151 (Strix Halo) are
  tuned on their hardware; gfx1150's rows are copies of gfx1151's (no gfx1150
  available; compiled for gfx1150 as a check), because the CI test requires every
  family's tables to serve the same shapes.

## How this differs from the usual flow: no vLLM rebuilds

`tools/tables.py` (enabled by `RDNA_TABLES=headers`, which every script here
sets) makes the backend read its table rows from this workspace's
`csrc/rocm/rdna_*_configs.h` instead of the installed `_C`, and `jit.py` runs
them as JIT builds of this workspace's kernel. So a machine can tune, apply
(`--apply` writes the headers), tune prefill batches on the applied prefill rows,
and A/B the result against TRITON_ATTN without ever rebuilding vLLM. vLLM is
rebuilt once, at the end, from the merged tables (for the e2e tests and the PR).

## What is in here

| Path | What |
|---|---|
| `benchmarks/kernels/rocm_rdna_hip_attn/tools/` | The tuner from ROCm/vllm `gfx11`, ported to upstream's kernel; `tables.py` (header-backed tables) |
| `benchmarks/attention_benchmarks/` | The fork's benchmark harness (tune.py times through it), fixed for upstream vLLM |
| `csrc/rocm/` | The RDNA kernel sources (main `d9a012ef08` + PR #69877) and tables, with gfx1100's own decode_batch, prefill and prefill_batch tables (copies of gfx1151's). `--apply` writes here |
| `patches/vllm_pr69877_on_d9a012ef08.patch` | PR #69877 as applied to main `d9a012ef08` here; every machine's vLLM must have this kernel |
| `preflight.py`, `smoke.py` | Machine check; a few points of every tuning mode on the Glimmer shapes (~10 min) |
| `plan.py`, `worker.py`, `collect.py` | Job lists, the resumable per-GPU job runner (`--status`), decision merging/summary |
| `run_ab.sh`, `ab_sweep/` | ROCM_RDNA_ATTN vs TRITON_ATTN layer A/B (dense preset) on the workspace's tables |
| `export_arch.sh` | Packs one machine's results for the merge |
| `merge_arches.py` | Applies every family's results into one set of tables, fills gfx1150, checks them like the CI test |
| `install_tables.sh` | Copies the tables into a vLLM tree (and widens the family-coverage test to gfx1100) |
| `e2e/` | The user's end-to-end commands (`commands.sh`), results under `e2e/results/` |

## Per machine (gfx1100, gfx1201, gfx1151)

Inside the Python environment with vLLM (main `d9a012ef08` + PR #69877, built
for the machine's arch):

```bash
python3 preflight.py                 # all "ok" (kernel sources must match)
python3 smoke.py --gpu 0             # "smoke passed"
python3 plan.py                      # 3 prefill, 24 decode, 24 decode_batch, 3 prefill_batch jobs

python3 worker.py --stages prefill decode decode_batch --gpus 0-3   # in tmux
python3 worker.py --status

# after those three stages:
python3 collect.py prefill
python3 benchmarks/kernels/rocm_rdna_hip_attn/tools/tune.py \
    --apply runs/prefill/decisions.jsonl --block-sizes 16 32
python3 worker.py --stages prefill_batch --gpus 0-3
python3 collect.py decode decode_batch prefill_batch
for s in decode decode_batch prefill_batch; do
  python3 benchmarks/kernels/rocm_rdna_hip_attn/tools/tune.py \
      --apply runs/$s/decisions.jsonl --block-sizes 16 32
done
python3 seed_spec.py --families <Family> --check   # fills untuned M 2..8 rows if any; checks them on GPU 0

GPUS="0 1 2 3" ./run_ab.sh            # ab_results/report_<arch>.md
./export_arch.sh                     # exports/glimmer_<family>_<host>_<date>.tar.gz
```

(`tune.py --apply` needs `RDNA_TABLES=headers` in the environment; the scripts set
it, so export it in the shell too: `export RDNA_TABLES=headers`.)

Decode search per family (set automatically by `worker.py`): gfx1100 wide
(`max_segments` up to 32, up to 384 workgroups), gfx1201 up to 256 workgroups,
gfx1151 the fork's own APU grid (what its existing tables were tuned with).

Estimates (gfx1100 measured: 1.4 s per decode point, 2.3 s per batched point,
~16 min per prefill job, ~1 min per prefill-batch job):

| Family | Decode + batched points (M 1..8) | GPU-hours | Wall |
|---|---:|---:|---:|
| gfx1100 | ~141k (M=1 ~11k) | ~65 | ~8-9 h on 8 GPUs, ~16-17 h on 4 |
| gfx1201 | ~141k | ~55-75 | per GPU count |
| gfx1151 | ~70k (smaller grid) | ~50-70 (slower GPU) | ~2-3 days on 1 GPU |

Plus the A/B (`run_ab.sh`, ~5 min on 4 GPUs). M=1 only (`--m 1`) is ~13x less.

## After all arches

On one machine, in a clean clone of this workspace (tables as shipped):

```bash
git clone /path/to/rdna_glimmer merged && cd merged
export RDNA_TABLES=headers
python3 merge_arches.py exports/glimmer_Gfx1100_*.tar.gz \
    exports/glimmer_Gfx1201_*.tar.gz exports/glimmer_Gfx1151_*.tar.gz
./install_tables.sh /path/to/vllm      # then rebuild vLLM's _C
pytest -q tests/kernels/attention/test_rocm_rdna_hip.py   # in the vLLM tree
```

Then the e2e tests (`e2e/`) with `--attention-backend ROCM_RDNA_ATTN` against
`TRITON_ATTN`, on each arch's rebuilt vLLM.

The merged tables give gfx1100 its own decode_batch/prefill/prefill_batch tables
(as the gfx1100 tuning campaign does), so a PR of them stacks on that change; the
gfx1100, gfx1201, gfx1151 and gfx1150 rows of the three new shapes are the PR's
content.

## Changes to the fork's tuner

The tuner lives in ROCm/vllm (`gfx11` branch), whose kernels have moved on from
upstream's; adapted to PR #69877's kernel:

- `tune.py`: `gfx1100` family; wider decode search for big GPUs
  (`RDNA_TUNE_WIDE`, `RDNA_TUNE_MAX_WG`); prefill and prefill-batch `--apply`
  without the fork-only `causal` field.
- `jit.py`: builds pass the `Arch` template argument upstream's
  `launch_decode`/`launch_prefill` require; it counts its own launches to tell
  which kernel ran (upstream's impl has no `prefill_calls`).
- `utils.py`: approximate W7900 roofline peaks; no `row_tiles` prefill knob.
- `tables.py` (new): header-backed tables (`RDNA_TABLES=headers`,
  `RDNA_TABLES_FAMILY`), hooked into `tune.py` and `matrix.py`.
- `attention_benchmarks`: the fork's harness; `AttentionSpec` without
  `sliding_window`; `MockLayer.use_mm_prefix`.
- `ab_sweep/rdna_ab_sweep.py`: `--tables-from <workspace>`.
