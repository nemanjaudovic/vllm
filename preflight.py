#!/usr/bin/env python3
"""Check this machine before the tuning campaign. Run it inside the same
Python environment the workers will use:

    python3 preflight.py            # all checks, GPU 0
    HIP_VISIBLE_DEVICES=3 python3 preflight.py

Checks: the GPU is a gfx1100 and how many CUs it has; vLLM imports and its _C
carries the RDNA tables for gfx1100; the installed vLLM's RDNA kernel sources
are the ones in csrc/rocm here (the tuner compiles these, the backend's
current rows come from the installed build); one JIT build compiles and runs;
disk space for the JIT cache.
"""

import hashlib
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "benchmarks/kernels/rocm_rdna_hip_attn/tools"
KERNEL_FILES = ("rdna_decode_attn.cu", "rdna_prefill_attn.cu", "rdna_attn_common.cuh", "rdna_attn_launch.h")
ok = True


def bad(msg):
    global ok
    ok = False
    print(f"FAIL  {msg}")


def good(msg):
    print(f"ok    {msg}")


def digest(d: Path) -> str:
    h = hashlib.sha256()
    for f in KERNEL_FILES:
        h.update((d / f).read_bytes())
    return h.hexdigest()[:16]


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        bad("no GPU visible to torch")
        sys.exit(1)
    prop = torch.cuda.get_device_properties(0)
    arch = prop.gcnArchName.split(":")[0]
    (good if arch == "gfx1100" else bad)(f"GPU 0: {prop.name}, {arch}, multi_processor_count={prop.multi_processor_count}, "
                                         f"{prop.total_memory / 2**30:.0f} GiB")
    print(f"      prefill_target_workgroups = 4 * {prop.multi_processor_count} = {4 * prop.multi_processor_count}"
          " (the batched-prefill planner's one-per-SIMD target)")
    print(f"      GPUs visible: {torch.cuda.device_count()}")

    import vllm
    import vllm._C  # noqa: F401  registers torch.ops._rocm_C

    good(f"vllm {vllm.__version__} at {Path(vllm.__file__).parent}")
    try:
        n = {op: len(getattr(torch.ops._rocm_C, op)()) for op in
             ("rdna_decode_configs", "rdna_decode_batch_configs", "rdna_prefill_configs", "rdna_prefill_batch_configs")}
        good(f"_C RDNA tables for this GPU: {n}")
    except Exception as e:  # noqa: BLE001
        bad(f"_C has no RDNA tables for this GPU ({e}); build vLLM with PYTORCH_ROCM_ARCH=gfx1100 and PR #69877")

    tree = Path(vllm.__file__).resolve().parents[1] / "csrc" / "rocm"
    mine = digest(ROOT / "csrc/rocm")
    if (tree / KERNEL_FILES[0]).exists():
        theirs = digest(tree)
        (good if theirs == mine else bad)(
            f"kernel sources: installed tree {theirs}, workspace {mine}"
            + ("" if theirs == mine else " -- every machine of this campaign must run the same kernel: build vLLM "
               "from main d9a012ef08 + patches/vllm_pr69877_on_d9a012ef08.patch")
        )
        for h in ("rdna_decode_batch_configs.h", "rdna_prefill_configs.h", "rdna_prefill_batch_configs.h", "rdna_registry.cu"):
            same = (tree / h).read_bytes() == (ROOT / "csrc/rocm" / h).read_bytes()
            print(f"      {h}: {'same as' if same else 'differs from'} the installed tree"
                  + ("" if same else " (expected: the campaign reads tables from this workspace; vLLM is rebuilt only after the merge)"))
    else:
        print(f"WARN  no csrc/rocm next to the installed vllm ({tree}); cannot compare kernel sources")

    sys.path.insert(0, str(TOOLS))
    sys.path.insert(0, str(ROOT / "benchmarks/attention_benchmarks"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import jit
    import vllm.v1.attention.ops.rocm_rdna_hip as R

    jit.install()
    v = R.KernelVariant(128, 32, 8, 1, 16, 1, max_segments=8, waves=4, dtype=torch.float16)
    mod = jit.load(v)
    if mod is None:
        bad(f"JIT build failed: {jit.failure(v)}")
    else:
        import tune

        err = tune.check(mod, v)
        (good if err < tune.RTOL["fp16"] else bad)(f"JIT build of {v.name} runs, max rel error {err:.2e}")

    cache = Path(os.environ.get("VLLM_CACHE_ROOT", Path.home() / ".cache/vllm"))
    cache.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(cache).free / 2**30
    (good if free > 60 else bad)(f"{free:.0f} GiB free for the JIT cache at {cache} (~30 KB per build; the decode grids build ~900k)")
    print("\nall checks passed" if ok else "\nsome checks FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
