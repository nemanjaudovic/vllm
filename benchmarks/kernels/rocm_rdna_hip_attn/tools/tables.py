"""Serve the RDNA config tables from this workspace's csrc/rocm headers
instead of the installed vLLM's _C.

With RDNA_TABLES=headers (the campaign scripts set it), every lookup in
vllm.v1.attention.ops.rocm_rdna_hip (decode, batched decode, prefill, prefill
batch) reads the rows of one GPU family's tables from csrc/rocm/rdna_*_configs.h,
and jit.install() makes the backend run JIT builds of them. Rows `tune.py
--apply` writes are therefore live in the next process without rebuilding vLLM,
and shapes _C has no builds for (new shapes) can be tuned and benchmarked.

The family is the current GPU's (tune.gpu_family()), or RDNA_TABLES_FAMILY
(e.g. Gfx1201) to read another family's tables, as merge_arches.py does when it
applies decisions measured on other GPUs.
"""

import functools
import os
import re
from pathlib import Path

_CSRC = Path(__file__).resolve().parents[4] / "csrc" / "rocm"
# _C op -> (header, table name suffix)
_OPS = {
    "rdna_decode_configs": ("rdna_decode_configs.h", "DecodeConfigs"),
    "rdna_decode_batch_configs": ("rdna_decode_batch_configs.h", "DecodeBatchConfigs"),
    "rdna_prefill_configs": ("rdna_prefill_configs.h", "PrefillConfigs"),
    "rdna_prefill_batch_configs": ("rdna_prefill_batch_configs.h", "PrefillBatchConfigs"),
}
_ENTRY = re.compile(r"^\s*\{([\w:, ]+)\},$")
_installed = False


def enabled() -> bool:
    return os.environ.get("RDNA_TABLES", "") == "headers"


def family() -> str:
    fam = os.environ.get("RDNA_TABLES_FAMILY")
    if fam:
        return fam
    import tune

    return tune.gpu_family()


def _value(tok: str) -> int:
    tok = tok.strip()
    if tok.startswith("HeadDim::k"):
        return int(tok.removeprefix("HeadDim::k"))
    if tok.startswith("Dtype::"):
        return {"Dtype::kFp16": 0, "Dtype::kBf16": 1}[tok]
    return int(tok)


def rows(op_name: str, fam: str | None = None) -> list[list[int]]:
    """The entries of one family's table, as ints in the header's field order."""
    header, suffix = _OPS[op_name]
    text = (_CSRC / header).read_text()
    m = re.search(rf"inline constexpr \w+ k{fam or family()}{suffix}\[\] = \{{\n(.*?)\n\}};", text, re.S)
    if not m:
        raise RuntimeError(f"{header}: no k{fam or family()}{suffix} table")
    return [
        [_value(t) for t in e[1].split(",")]
        for e in map(_ENTRY.match, m.group(1).split("\n"))
        if e
    ]


def install() -> None:
    """Make rocm_rdna_hip read the headers (idempotent)."""
    global _installed
    if _installed:
        return
    import vllm.v1.attention.ops.rocm_rdna_hip as R

    def built_fields(op_name: str, fields: tuple[str, ...]) -> list[dict[str, int]]:
        out = []
        for r in rows(op_name):
            if len(r) != len(fields):
                raise RuntimeError(f"{op_name}: entry has {len(r)} fields, expected {len(fields)} {fields}")
            out.append(dict(zip(fields, r, strict=True)))
        return out

    R._built_fields = built_fields
    for name in ("_builds", "_by_key", "_prefill_builds", "_prefill_table", "_prefill_batch_table"):
        fn = getattr(R, name, None)
        if isinstance(fn, functools._lru_cache_wrapper):
            fn.cache_clear()
    _installed = True
    print(f"# tables: k{family()}* from {_CSRC} (RDNA_TABLES=headers)", flush=True)


def maybe_install() -> None:
    if enabled():
        install()
