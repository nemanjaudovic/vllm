# Handoff: gfx1100 Glimmer/Mistral TP4 campaign (state on 2026-12-29)

This branch (`rdna-glimmer-tuning`) is the tuning workspace of the gfx1100 campaign
(see `GLIMMER.md`, `AGENTS.md`). The vLLM side is branch `rdna-glimmer-mistral-tp4` of the
same fork: main `d9a012ef08` + PR #69877 (Sylvan Liu's two commits) + gfx1100's own
decode_batch/prefill/prefill_batch tables + the rows below. Its tables equal this
workspace's `csrc/rocm/*_configs.h` and `rdna_registry.cu`.

## Done on gfx1100 (W7900, 4 GPUs)

- Prefill, prefill batches, decode M=1 (one sequence and batched) for 8/1/128 w0,
  8/1/128 w2048 and 8/2/128, applied at pages 16 and 32 (commit "Gfx1100: apply ...").
- Decode M 2..8 (spec decode): untuned placeholders from `seed_spec.py`.
- A/B vs TRITON_ATTN (`handoff/report_gfx1100.md`, 3312 cells, all kernel, all
  numerically ok): decode 1.34x, decode_batch 1.37x, prefill 2.19x, prefill_batch
  1.52x, mixed 2.30x; spec decode (placeholders) one sequence 0.80x (8/2/128 0.43x,
  worst 0.12x at 32-64k), batched 1.66x.
- Export of those decisions: `handoff/glimmer_Gfx1100_asr2_20261228_1944.tar.gz`
  (superseded by the export after the spec-decode run below).

## Next on a gfx1100 machine: spec decode (M 2..8)

Build vLLM from branch `rdna-glimmer-mistral-tp4` (or main d9a012ef08 + PR #69877;
the tuner reads tables from this workspace's headers either way), then here:

```bash
export RDNA_TABLES=headers
python3 preflight.py
python3 plan.py --stages decode decode_batch --m 2 3 4 5 6 7 8   # 21 + 21 jobs
python3 worker.py --stages decode decode_batch --gpus 0-7        # tmux; ~8-9 h on 8 GPUs
python3 collect.py decode decode_batch
# apply only the M 2..8 decisions (see below why)
for s in decode decode_batch; do
  cat runs/$s/decisions/*-m[2-8].jsonl > runs/$s/spec_decisions.jsonl
  python3 benchmarks/kernels/rocm_rdna_hip_attn/tools/tune.py \
      --apply runs/$s/spec_decisions.jsonl --block-sizes 16 32
done
GPUS="0 1 2 3 4 5 6 7" ./run_ab.sh
./export_arch.sh
```

The placeholders are the current rows, so each M is A/B'd against them and only a
winner replaces them.

`runs/*/decisions/` and `runs/*/state/` of the finished jobs are in this branch, so
`collect.py` and `export_arch.sh` include them and the new export is the single
gfx1100 export for `merge_arches.py` (it fills the placeholders before applying
decisions measured on them). Apply only the new decisions here: the old ones are
already in the tables and would be refused ("the row changed since it was measured").

Then copy the tables into the vLLM branch with `./install_tables.sh <vllm tree>` and
commit there.

# gfx1100 spec decode (M 2..8): state on 2026-12-30

- All 42 jobs done on W7900 (one sequence and batched; 8/1/128 w0, 8/1/128 w2048,
  8/2/128). Winners applied at pages 16 and 32: 80 one-sequence and 8 batched rows
  replaced; `seed_spec.py --check`: 168/168 rows correct.
- Kept as placeholders: one sequence 8/1/128 w0 M=4, and 19 of the 21 batched jobs
  (all but 8/1/128 w2048 M=2 and 8/2/128 M=8), where no candidate passed the tuner.
- A/B vs TRITON_ATTN (`handoff/report_gfx1100.md`, 3312 cells, all kernel, all
  numerically ok): spec decode one sequence 1.47x (was 0.80x), batched 1.68x (was
  1.66x); decode 1.34x, decode_batch 1.36x, prefill 2.22x, prefill_batch 1.51x,
  mixed 2.32x.
- Weak spots: one sequence 8/1/128 w0 M=4 0.72x, worst 0.29x at 64k (the best
  candidate scores 3.76x over the placeholder but is 8% slower at 128 tokens, so the
  tuner rejected it); batches of 2 long sequences on 8/2/128 (worst 0.38x) and
  8/1/128 w0 (worst 0.54x).
- Export: `handoff/glimmer_Gfx1100_super1_20261230_1747.tar.gz` (replaces the
  2026-12-28 one). The rows are in vLLM branch `rdna-glimmer-mistral-tp4`.

# gfx1201 (R9700S, 8 GPUs): state on 2026-12-29

- Tuned on vLLM main `a3e3e9e93` (same RDNA kernel sources as this workspace), ROCm
  10.4 nightly: prefill, prefill batches and decode M=1 (one sequence and batched) for
  8/1/128 w0, 8/1/128 w2048 and 8/2/128, applied at pages 16 and 32 to the `kGfx1201*`
  tables (186 rows).
- A/B vs TRITON_ATTN (`handoff/report_gfx1201.md`, 1548 cells, all kernel, all
  numerically ok). Without the 48 mixed cells that have M > 1 decodes: decode 1.30x,
  decode_batch 1.25x, prefill 1.87x, prefill_batch 1.46x, mixed 1.64x. Weak spot: many
  short decodes plus a short prefill (worst 0.52x, 32q1s1k_2q1k on 8/1/128 w0).
- Export: `handoff/glimmer_Gfx1201_mkm-33cv-super4_20261229_1122.tar.gz`. The files in
  `runs/` on this branch are gfx1100's; gfx1201's have the same names and are only in
  the export.
- **Spec decode (M 2..8), added later on 2026-12-29:** 42 jobs (one sequence and batched,
  same three shapes), tuned at fp16 / page 16, each winner applied to fp16 and bf16 at
  pages 16 and 32: 168 rows, all 168 correct on the GPU. A/B vs TRITON_ATTN
  (`handoff/report_gfx1201_spec.md`, 3864 cells, 3792 timed, 72 on Triton because the
  batch exceeds the decode scratch): one sequence 1.50x, batched 1.54x, mixed 1.31x;
  worst 0.49x (32q3s1k_q512 on 8/1/128 w0). Export with these jobs:
  `handoff/glimmer_Gfx1201_mkm-33cv-super4_20261230_1024.tar.gz`.
- Decode builds with more than 8 query rows per workgroup miss `tune.check`'s fp16
  limit here (relative error 3.5-5.7e-2 against 1e-3), including 33 of the 80 shipped
  single-sequence D=128 rows checked. The tuner rejects them, so no new row uses one.
  Cause not known yet; a fix in the kernel source means tuning M 2..8 again.

# gfx1151 (Radeon 8060S, Strix Halo, 1 GPU): state on 2026-12-30

- Tuned on vLLM main `3a6e000943` + PR #69877 (same RDNA kernel sources as this
  workspace), ROCm 10.3.0rc1: prefill, prefill batches and decode M=1 (one sequence and
  batched) for 8/1/128 w0, 8/1/128 w2048 and 8/2/128, applied at pages 16 and 32 to the
  `kGfx1151*` tables (202 rows).
- A/B vs TRITON_ATTN (`handoff/report_gfx1151.md`, 1548 cells, all kernel, all
  numerically ok). Without the 48 mixed cells that have M > 1 decodes: decode 1.75x,
  decode_batch 1.25x, prefill 3.65x, prefill_batch 3.48x, mixed 3.07x; worst 0.95x
  (64q1s1k_q512 on 8/2/128 w0). Those 48 cells ran on `seed_spec.py` placeholders.
- Export: `handoff/glimmer_Gfx1151_strix-halo_20261229_1839.tar.gz` (M=1 only; its A/B
  results leave out the spec-decode cells).
- **Spec decode (M 2..8) is not in these tables yet**, neither tuned rows nor
  placeholders; tuning is running. The placeholders are slow for 8/2/128 with one
  sequence (0.77x Triton, worst 0.39x), so do not ship them for gfx1151. M 2..8 is
  tuned with the rows absent (`current` is null), so the decisions apply directly to
  these tables. A new export will replace this one.
