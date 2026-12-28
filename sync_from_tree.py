#!/usr/bin/env python3
"""Make this workspace's csrc/rocm match a vLLM tree (with PR #69877), plus
gfx1100's own decode_batch, prefill and prefill_batch tables.

    python3 sync_from_tree.py /path/to/vllm          # e.g. after preflight FAILs
                                                      # on "kernel sources"
    python3 sync_from_tree.py /path/to/vllm --check  # only report

Copies every csrc/rocm/rdna_* file from the tree, then, where the tree's
tables still alias gfx1151's for gfx1100, adds kGfx1100DecodeBatchConfigs,
kGfx1100PrefillConfigs and kGfx1100PrefillBatchConfigs (copies of gfx1151's)
and points the registry and the per-Arch spans at them. Idempotent.

Refuses once tuning results exist (runs/*/decisions/*.jsonl): decisions record
a digest of the kernel sources and `--apply` refuses others, so syncing
mid-campaign would orphan them. Use --force to sync anyway (e.g. before any
real run).
"""

import argparse
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc/rocm"
TABLES = (
    ("rdna_decode_batch_configs.h", "DecodeBatchConfigs"),
    ("rdna_prefill_configs.h", "PrefillConfigs"),
    ("rdna_prefill_batch_configs.h", "PrefillBatchConfigs"),
)


def add_gfx1100_tables(csrc: Path) -> list[str]:
    """gfx1100's own tables where gfx1100 still uses gfx1151's; what changed."""
    changed = []
    for fn, name in TABLES:
        p = csrc / fn
        s = p.read_text()
        if f"kGfx1100{name}[]" not in s:
            m = re.search(rf"inline constexpr \w+ kGfx1151{name}\[\] = \{{\n.*?\n\}};\n", s, re.S)
            if not m:
                raise SystemExit(f"{fn}: no kGfx1151{name} table")
            copy = (
                "// gfx1100's (RDNA3, 96 CUs), started as a copy of gfx1151's; rows\n"
                "// replaced by tools/tune.py --apply on a gfx1100.\n"
                + m.group(0).replace(f"kGfx1151{name}[]", f"kGfx1100{name}[]")
            )
            s = s[: m.end()] + "\n" + copy + s[m.end() :]
            changed.append(f"{fn}: added kGfx1100{name}")
        # The per-Arch span array: Arch::kGfx1100 is the last slot.
        span = re.search(rf"(inline constexpr std::span<const \w+> k{name}\[\] = \{{)(.*?)(\}};)", s, re.S)
        if not span:
            raise SystemExit(f"{fn}: no k{name}[] span array")
        items = [x.strip() for x in span.group(2).replace("\n", " ").split(",") if x.strip()]
        if len(items) != 4:
            raise SystemExit(f"{fn}: k{name}[] has {len(items)} slots, expected 4 (Arch order 1151, 1150, 1201, 1100)")
        if items[3] != f"kGfx1100{name}":
            items[3] = f"kGfx1100{name}"
            body = "\n    " + ", ".join(items[:2]) + ",\n    " + ", ".join(items[2:])
            s = s[: span.start()] + span.group(1) + body + span.group(3) + s[span.end() :]
            changed.append(f"{fn}: Arch::kGfx1100 slot -> kGfx1100{name}")
        p.write_text(s)
    r = csrc / "rdna_registry.cu"
    s = r.read_text()
    for kind, name in (("LaunchFn", "DecodeBatchConfigs"), ("PrefillFn", "PrefillConfigs")):
        old = f"static {kind} gfx1100[std::size(kGfx1151{name})]"
        if old in s:
            s = s.replace(old, f"static {kind} gfx1100[std::size(kGfx1100{name})]")
            changed.append(f"rdna_registry.cu: gfx1100 {name} launchers sized by kGfx1100{name}")
        elif f"static {kind} gfx1100[std::size(kGfx1100{name})]" not in s:
            raise SystemExit(f"rdna_registry.cu: no gfx1100 launcher array for {name}; is PR #69877 in the tree?")
    r.write_text(s)
    return changed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tree")
    p.add_argument("--check", action="store_true")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    src = Path(a.tree).resolve() / "csrc/rocm"
    if not (src / "rdna_registry.cu").exists():
        raise SystemExit(f"{src}: not a vLLM tree with the RDNA kernels")
    if "kGfx1100" not in (src / "rdna_decode_configs.h").read_text():
        raise SystemExit(f"{src}: no gfx1100 decode table; PR #69877 is not in this tree")
    files = sorted(f.name for f in src.glob("rdna_*"))
    differ = [f for f in files if not (CSRC / f).exists() or (CSRC / f).read_bytes() != (src / f).read_bytes()]
    print(f"{len(differ)} of {len(files)} rdna_* files differ from the tree: {differ}")
    if a.check:
        return
    decided = list(ROOT.glob("runs/*/decisions/*.jsonl"))
    if decided and not a.force:
        raise SystemExit(f"{len(decided)} decision files exist under runs/; refusing (see --force in the docstring)")
    backup = ROOT / "runs" / f"csrc_backup_{time.strftime('%Y%m%d_%H%M%S')}"
    backup.mkdir(parents=True)
    for f in CSRC.glob("rdna_*"):
        shutil.copy2(f, backup / f.name)
    for f in files:
        shutil.copy2(src / f, CSRC / f)
    for line in add_gfx1100_tables(CSRC):
        print("  " + line)
    print(f"synced from {src} (previous files in {backup}); run preflight.py, then plan.py")


if __name__ == "__main__":
    sys.exit(main())
