#!/usr/bin/env bash
# Run rdna_ab_sweep.py on one or more GPUs of the SAME arch, one process per
# GPU (cells are sharded), restarting a process that dies (a GPU fault in one
# cell): the sweep resumes and records that cell as "crashed".
#
#   GPUS="0 1 2 3 4 5 6 7" PRESET=full ./run_sweep.sh [extra rdna_ab_sweep.py args]
#
# Env: GPUS (default "0 1 2 3 4 5 6 7"), PRESET (quick|full, default quick),
#      OUTDIR (default ./results), PYTHON (default python3).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
GPUS=(${GPUS:-0 1 2 3 4 5 6 7})
PRESET=${PRESET:-quick}
OUTDIR=${OUTDIR:-$HERE/results}
PYTHON=${PYTHON:-python3}
mkdir -p "$OUTDIR"

ARCH=$(HIP_VISIBLE_DEVICES=${GPUS[0]} "$PYTHON" -c \
  "import torch; print(torch.cuda.get_device_properties(0).gcnArchName.split(':')[0])")
N=${#GPUS[@]}
echo "arch $ARCH, GPUs ${GPUS[*]}, preset $PRESET -> $OUTDIR"

run_shard() {
  local i=$1 gpu=$2; shift 2
  local out="$OUTDIR/${ARCH}_${PRESET}_shard${i}of${N}.csv"
  local log="$OUTDIR/${ARCH}_${PRESET}_shard${i}of${N}.log"
  for attempt in $(seq 1 50); do
    HIP_VISIBLE_DEVICES=$gpu "$PYTHON" "$HERE/rdna_ab_sweep.py" \
      --preset "$PRESET" --shard "$i/$N" --out "$out" "$@" >>"$log" 2>&1
    rc=$?
    [ $rc -eq 0 ] && { echo "shard $i done"; return 0; }
    echo "shard $i exited rc=$rc (attempt $attempt), resuming" | tee -a "$log"
    sleep 5
  done
}

for i in "${!GPUS[@]}"; do
  run_shard "$i" "${GPUS[$i]}" "$@" &
done
wait
"$PYTHON" "$HERE/summarize.py" "$OUTDIR"/${ARCH}_${PRESET}_shard*of${N}.csv \
  -o "$OUTDIR/report_${ARCH}_${PRESET}.md"
