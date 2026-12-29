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
