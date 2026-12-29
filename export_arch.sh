#!/usr/bin/env bash
# Pack this machine's campaign results for merge_arches.py on another machine.
#
#   ./export_arch.sh            -> exports/glimmer_<family>_<host>_<date>.tar.gz
#
# Contains the per-job and collected decisions of every stage, worker status,
# the A/B sweep results (ab_results/), the e2e results (e2e/results/), and this
# family's tuned tables as a diff of csrc/rocm (for reference; merge_arches.py
# re-applies the decisions).
set -euo pipefail
cd "$(dirname "$0")"
python3 collect.py prefill decode decode_batch prefill_batch > runs/collect_summary.txt 2>&1 || true
fam=$(python3 - <<'EOF'
import glob, json
for f in sorted(glob.glob("runs/*/decisions/*.jsonl")):
    for line in open(f):
        if line.strip():
            print(json.loads(line).get("family", "unknown")); raise SystemExit
print("unknown")
EOF
)
python3 worker.py --status > runs/worker_status.txt 2>&1 || true
base=$(git -c safe.directory="*" rev-parse -q --verify shipped || echo 3b73482053)  # tables as shipped
git -c safe.directory="*" diff "$base" -- csrc/rocm > runs/tables_${fam}.diff || true
mkdir -p exports
out="exports/glimmer_${fam}_$(hostname)_$(date +%Y%m%d_%H%M).tar.gz"
tar -czf "$out" \
  runs/collect_summary.txt runs/worker_status.txt runs/tables_${fam}.diff \
  $(ls -d runs/{prefill,decode,decode_batch,prefill_batch}/decisions runs/{prefill,decode,decode_batch,prefill_batch}/decisions.jsonl runs/{prefill,decode,decode_batch,prefill_batch}/logs 2>/dev/null) \
  $(ls -d ab_results e2e/results 2>/dev/null)
echo "family $fam -> $out"
cat runs/collect_summary.txt
