# End-to-end tests (Muse Glimmer, TP4)

`commands.sh` holds the user's e2e commands (server launch + benchmark/eval).
Run them only after the tuned tables are installed into the vLLM tree and vLLM
is rebuilt (GLIMMER.md, "After all arches"), or, per machine, for the TRITON_ATTN
baseline. Put every output under `e2e/results/<arch>/` (export_arch.sh packs it).

Check in each ROCM_RDNA_ATTN run's server log:
- `ROCM_RDNA_ATTN falling back to Triton: ...` lines: there must be none for
  8/1/128 (window 0 or 2048). One means a missing row (shape/page) or an
  unsupported feature; report the line.
- the KV block size vLLM picked (16 without DFlash, expected 32 with it at TP4).
