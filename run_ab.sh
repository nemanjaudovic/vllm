#!/usr/bin/env bash
# ROCM_RDNA_ATTN vs TRITON_ATTN on the campaign's shapes, with this
# workspace's tables (applied rows, no vLLM rebuild) run as JIT builds.
#
#   GPUS="0 1 2 3" ./run_ab.sh                 # dense preset, 8/1/128 (both windows) and 8/2/128, pages 16/32
#   GPUS="0" PRESET=quick SHAPES=8/1/128 ./run_ab.sh
#
# Results: ab_results/<arch>_<preset>_shard*.csv, report ab_results/report_<arch>.md
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export GPUS="${GPUS:-0 1 2 3 4 5 6 7}" PRESET="${PRESET:-dense}" OUTDIR="${OUTDIR:-$here/ab_results}"
SHAPES="${SHAPES:-8/1/128,8/2/128}"
"$here/ab_sweep/run_sweep.sh" --tables-from "$here" --shapes "$SHAPES" "$@"
arch=$(HIP_VISIBLE_DEVICES=${GPUS%% *} python3 -c "import torch; print(torch.cuda.get_device_properties(0).gcnArchName.split(':')[0])" 2>/dev/null | tail -1)
python3 "$here/ab_sweep/summarize.py" "$OUTDIR"/${arch}_${PRESET}_shard*.csv --stat median -o "$OUTDIR/report_${arch}.md" || true
echo "report: $OUTDIR/report_${arch}.md"
