#!/usr/bin/env bash
# Copy this workspace's RDNA config tables (with gfx1100's own tables and
# whatever `tune.py --apply` wrote into them) into a vLLM tree, and widen the
# family-coverage test to gfx1100. Then rebuild that tree's _C.
#
#   ./install_tables.sh /path/to/vllm
#
# Stop the workers first (touch runs/STOP): rebuilding replaces the _C the
# running tuners use.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
tree="${1:?usage: $0 /path/to/vllm}"
[ -f "$tree/csrc/rocm/rdna_registry.cu" ] || { echo "$tree is not a vLLM tree with PR #69877"; exit 1; }

# The kernels must be the ones the tables were tuned on.
for f in rdna_decode_attn.cu rdna_prefill_attn.cu rdna_attn_common.cuh rdna_attn_launch.h; do
  cmp -s "$here/csrc/rocm/$f" "$tree/csrc/rocm/$f" || { echo "kernel source differs: $f"; exit 1; }
done

for f in rdna_decode_configs.h rdna_decode_batch_configs.h rdna_prefill_configs.h \
         rdna_prefill_batch_configs.h rdna_registry.cu; do
  cp "$here/csrc/rocm/$f" "$tree/csrc/rocm/$f"
  echo "installed csrc/rocm/$f"
done

python3 - "$tree/tests/kernels/attention/test_rocm_rdna_hip.py" <<'EOF'
import sys
from pathlib import Path
p = Path(sys.argv[1]); s = p.read_text()
old = '''def test_family_configs_cover_the_same_shapes(kind, shape_fields):
    """gfx1150's and gfx1201's tables serve the shapes gfx1151's serve."""
    shapes = _config_shapes(kind, shape_fields)
    assert shapes["Gfx1151"]
    assert shapes["Gfx1151"] == shapes["Gfx1150"] == shapes["Gfx1201"]


def test_gfx1100_decode_configs_cover_the_same_shapes():
    """gfx1100's decode table serves the shapes gfx1151's serves."""
    shapes = _config_shapes("decode", 7)
    assert shapes["Gfx1151"] and shapes["Gfx1151"] == shapes["Gfx1100"]'''
new = '''def test_family_configs_cover_the_same_shapes(kind, shape_fields):
    """gfx1150's, gfx1201's and gfx1100's tables serve the shapes gfx1151's
    serve."""
    shapes = _config_shapes(kind, shape_fields)
    assert shapes["Gfx1151"]
    assert (
        shapes["Gfx1151"]
        == shapes["Gfx1150"]
        == shapes["Gfx1201"]
        == shapes["Gfx1100"]
    )'''
if old in s:
    p.write_text(s.replace(old, new)); print("widened the family-coverage test to gfx1100")
elif new in s:
    print("family-coverage test already covers gfx1100")
else:
    print("WARN: family-coverage test not recognised; update it by hand")
EOF
echo "now rebuild $tree (see TUNING.md, 'Rebuilding vLLM')"
