#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A/B attention-layer microbenchmark: ROCM_RDNA_ATTN vs TRITON_ATTN.

Both backends are driven through vLLM's own objects: each backend's metadata
builder builds its metadata from the same CommonAttentionMetadata, and each
impl's forward() runs on the very same Q, KV cache and output tensors (both
backends use the packed [num_blocks, Hkv, page, 2*D] cache). So a cell times
exactly what serving runs for one attention layer of one step.

The sweep is discovered from the kernel tables compiled into this _rocm_C
(rdna_{decode,decode_batch,prefill,prefill_batch}_configs), so it covers every
(Hq, Hkv, D, window, page, dtype) the current GPU family has builds for, on
gfx1100, gfx1151, gfx1201, ... alike.

Timing (per backend, per cell):
  * cold cache by rotation: R copies ("layers") of Q, KV cache and output,
    R * footprint >= --rotate-mb (default 512 MiB, several times the
    Infinity Cache / L2), and consecutive calls use consecutive copies.
    --cold-mode flush instead clears a buffer between calls (untimed);
    --cold-mode warm reuses one copy (hot cache, for reference).
  * every call is timed by its own pair of HIP events; calls are pre-queued
    behind a GPU sleep so host launch overhead is not measured.
  * many calls per backend, in ABBA rounds; mean, median, std and min reported.
  * a cell whose RDNA call falls back to Triton is reported as rdna_fallback
    with the backend's reason, and not timed.
  * numerics: the outputs of both backends on copy 0 are compared.

Run with --help for options, --list to only print the cells.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import re
import sys
import tempfile
import time
import traceback
import types
from dataclasses import dataclass, field

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

import numpy as np  # noqa: E402
import torch  # noqa: E402

RDNA = "ROCM_RDNA_ATTN"
TRITON = "TRITON_ATTN"

# --------------------------------------------------------------------------
# Batch grammar (as benchmarks/attention_benchmarks):
#   (<count>)? q<q_len>(k)? (s<seq_len>(k)?)?   joined by "_"
# seq_len is the TOTAL sequence length (cached prefix + new tokens) and
# defaults to q_len. "8q1s4k" = 8 decodes of 1 token at 4096 tokens of KV.
# --------------------------------------------------------------------------
_SEG = re.compile(r"^(\d+)?q(\d+)(k?)(?:s(\d+)(k?))?$")


def parse_spec(spec: str) -> list[tuple[int, int]]:
    reqs: list[tuple[int, int]] = []
    for seg in spec.split("_"):
        m = _SEG.match(seg)
        if not m:
            raise ValueError(f"bad batch segment {seg!r} in {spec!r}")
        count = int(m.group(1) or 1)
        q = int(m.group(2)) * (1024 if m.group(3) else 1)
        s = int(m.group(4)) * (1024 if m.group(5) else 1) if m.group(4) else q
        if s < q:
            raise ValueError(f"seq_len < q_len in {seg!r}")
        reqs += [(q, s)] * count
    return reqs


def fmt_len(n: int) -> str:
    return f"{n // 1024}k" if n >= 1024 and n % 1024 == 0 else str(n)


def spec_of(count: int, q: int, s: int | None = None) -> str:
    c = "" if count == 1 else str(count)
    tail = "" if s is None or s == q else f"s{fmt_len(s)}"
    return f"{c}q{fmt_len(q)}{tail}"


# --------------------------------------------------------------------------
# Sweep axes
# --------------------------------------------------------------------------
PRESETS = {
    "quick": dict(
        decode_s=[512, 4096, 32768],
        decode_m=[1, 2, 4, 8],
        batch_bs=[(4, 16384), (16, 2048), (64, 1024)],
        batch_m=[1, 4],
        prefill_m=[128, 1024, 8192],
        prefill_prefix=[0, 16384],
        prefill_batches=["8q256", "2q2k", "4q128s16k", "q4k_15q64"],
        mixed=["32q1s1k_q2k", "q1s32k_q512s4k_q100", "8q4s4k_q1k"],
    ),
    "full": dict(
        decode_s=[128, 512, 1024, 2048, 4096, 8192, 16384, 32768],
        decode_m=[1, 2, 3, 4, 5, 6, 7, 8],
        batch_bs=[
            (2, 4096), (2, 32768), (4, 16384), (8, 4096), (8, 8192),
            (16, 2048), (16, 8192), (32, 1024), (32, 4096), (64, 1024),
            (64, 4096), (128, 1024),
        ],
        batch_m=[1, 2, 4, 8],
        prefill_m=[16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384],
        prefill_prefix=[0, 4096, 16384],
        prefill_batches=[
            "16q64", "8q256", "4q1k", "2q2k", "2q4k", "8q256s2k", "2q512s8k",
            "4q128s16k", "2q2k_2q512s4k", "q2ks16k_q512s4k", "q4k_15q64",
            "8q1k_8q64s4k",
        ],
        mixed=[
            "16q1s4k_2q1k", "32q1s1k_q2k", "64q1s1k_q2k", "4q1s8k_q512",
            "16q1s2k_q64s2k", "q1s32k_q512s4k_q100", "8q4s4k_q1k",
            "16q2s2k_q512s2k",
        ],
    ),
    # Denser decode / mixed grid: batched decode and spec decode over batch size x
    # context, uneven batches, and mixed batches = decode part x prefill part.
    "dense": dict(
        decode_s=[128, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536],
        decode_m=[1, 2, 3, 4, 5, 6, 7, 8],
        batch_bs=[(b, s) for b in (2, 4, 8, 16, 32, 64, 128)
                  for s in (1024, 4096, 16384)]
        + [(2, 32768), (4, 32768), (8, 32768)],
        batch_m=[1, 2, 4, 8],
        batch_uneven=["{m}s32k_15q{m}s1k", "{m}s16k_31q{m}s1k",
                      "4q{m}s8k_28q{m}s512", "{m}s64k_7q{m}s2k"],
        prefill_m=[16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384],
        prefill_prefix=[0, 4096, 16384],
        prefill_batches=[
            "16q64", "8q256", "4q1k", "2q2k", "2q4k", "8q256s2k", "2q512s8k",
            "4q128s16k", "2q2k_2q512s4k", "q2ks16k_q512s4k", "q4k_15q64",
            "8q1k_8q64s4k",
        ],
        mixed=[f"{d}_{p}" for d in (
            "4q1s4k", "16q1s2k", "16q1s8k", "32q1s1k", "64q1s1k", "8q1s16k",
            "q1s32k_15q1s1k")
            for p in ("q64s2k", "q512", "q512s8k", "q2k", "q2ks16k", "2q1k")]
        + ["8q4s4k_q1k", "16q2s2k_q512s2k", "4q8s8k_q512s4k", "32q4s1k_q2k",
           "q1s32k_q512s4k_q100"],
    ),
}

REGIONS = (
    "decode_single",   # 1 sequence, M = 1
    "specdec_single",  # 1 sequence, M = 2..8 (spec decode / MTP verify)
    "decode_batch",    # B sequences, M = 1
    "specdec_batch",   # B sequences, M = 2..8
    "prefill_single",  # 1 sequence, M >= 16, after a cached prefix
    "prefill_batch",   # several prefills / chunked prefills
    "mixed",           # decodes first, then prefills (one forward)
)


@dataclass(frozen=True)
class Shape:
    hq: int
    hkv: int
    d: int
    page: int
    window: int
    dtype: str  # "fp16" | "bf16"

    @property
    def name(self) -> str:
        w = f" w{self.window}" if self.window else ""
        return f"{self.hq}/{self.hkv}/{self.d}{w} p{self.page} {self.dtype}"


@dataclass
class Cell:
    region: str
    shape: Shape
    spec: str
    reqs: list[tuple[int, int]] = field(repr=False)
    decode_m: int = 0  # leading uniform decodes' M (mixed), for the reorder

    @property
    def key(self) -> str:
        s = self.shape
        return (f"{self.region}|{s.hq}|{s.hkv}|{s.d}|{s.window}|{s.page}|"
                f"{s.dtype}|{self.spec}")


TORCH_DTYPE = {"fp16": torch.float16, "bf16": torch.bfloat16}


def discover_builds():
    """The shapes this _rocm_C has builds for, per table."""
    from vllm.v1.attention.ops import rocm_rdna_hip as hip

    def dt(t):
        return "bf16" if t == torch.bfloat16 else "fp16"

    single: dict[Shape, set[int]] = {}
    batched: dict[Shape, set[int]] = {}
    for v in hip._builds(0):
        s = Shape(v.num_q_heads, v.num_kv_heads, v.head_size, v.page_size,
                  v.window, dt(v.dtype))
        single.setdefault(s, set()).add(v.max_query_len)
    for v in hip._builds(1):
        s = Shape(v.num_q_heads, v.num_kv_heads, v.head_size, v.page_size,
                  v.window, dt(v.dtype))
        batched.setdefault(s, set()).add(v.max_query_len)
    prefill: set[Shape] = set()
    for (hq, hkv, d, page, win, dtype) in hip._prefill_table():
        prefill.add(Shape(hq, hkv, d, page, win, dt(dtype)))
    pbatch = set(hip._prefill_batch_table())  # (hq, hkv, d, page, window)
    return single, batched, prefill, pbatch


def build_cells(preset: dict, builds) -> list[Cell]:
    single, batched, prefill, pbatch = builds
    shapes = sorted(set(single) | set(batched) | prefill,
                    key=lambda s: (s.d, s.hq, s.hkv, s.window, s.page, s.dtype))
    cells: list[Cell] = []
    for sh in shapes:
        ms = single.get(sh, set())
        for m in sorted(ms):
            if m not in preset["decode_m"]:
                continue
            region = "decode_single" if m == 1 else "specdec_single"
            for s in preset["decode_s"]:
                if s >= m:
                    spec = spec_of(1, m, s)
                    cells.append(Cell(region, sh, spec, parse_spec(spec)))
        mb = batched.get(sh, set())
        for m in sorted(mb):
            if m not in preset["batch_m"]:
                continue
            region = "decode_batch" if m == 1 else "specdec_batch"
            specs = [spec_of(b, m, s) for b, s in preset["batch_bs"]]
            uneven = preset.get("batch_uneven")
            if uneven is None:
                specs.append(f"{spec_of(1, m, 32768)}_{spec_of(15, m, 1024)}")
            else:
                specs += [("q" + u if u[0] == "{" else u).format(m=m)
                          for u in uneven]
            for spec in specs:
                cells.append(Cell(region, sh, spec, parse_spec(spec)))
        if sh in prefill:
            for m in preset["prefill_m"]:
                for pre in preset["prefill_prefix"]:
                    spec = spec_of(1, m, pre + m)
                    cells.append(Cell("prefill_single", sh, spec, parse_spec(spec)))
            for spec in preset["prefill_batches"]:
                cells.append(Cell("prefill_batch", sh, spec, parse_spec(spec)))
            if mb:
                for spec in preset["mixed"]:
                    reqs = parse_spec(spec)
                    dm = reqs[0][0] if reqs[0][0] <= 8 else 0
                    cells.append(Cell("mixed", sh, spec, reqs, decode_m=dm))
    return cells


# --------------------------------------------------------------------------
# vLLM plumbing
# --------------------------------------------------------------------------
class MockLayer:
    def __init__(self, device):
        one = torch.tensor(1.0, device=device)
        self._k_scale = self._v_scale = self._q_scale = self._prob_scale = one
        self._k_scale_float = self._v_scale_float = self._q_scale_float = 1.0
        self.mm_prefix_clamp_sliding_window = False
        self.use_mm_prefix = False  # text-only layer (newer TRITON_ATTN reads it)


_DUMMY_MODEL_DIR: str | None = None


def dummy_model_dir() -> str:
    """A config-only local model, so no download is needed."""
    global _DUMMY_MODEL_DIR
    if _DUMMY_MODEL_DIR is None:
        d = tempfile.mkdtemp(prefix="rdna_ab_model_")
        cfg = {
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 4096, "intermediate_size": 11008,
            "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "num_hidden_layers": 1, "vocab_size": 32000,
            "max_position_embeddings": 262144, "rms_norm_eps": 1e-5,
            "torch_dtype": "float16",
        }
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(cfg, f)
        _DUMMY_MODEL_DIR = d
    return _DUMMY_MODEL_DIR


def make_vllm_config(shape: Shape, model: str | None, max_seqs: int):
    from vllm.config import (CacheConfig, CompilationConfig, DeviceConfig,
                             LoadConfig, ModelConfig, ParallelConfig,
                             SchedulerConfig, VllmConfig)

    max_len = 131072
    model = model or dummy_model_dir()
    model_config = ModelConfig(
        model=model, tokenizer=model, trust_remote_code=False,
        dtype={"fp16": "float16", "bf16": "bfloat16"}[shape.dtype], seed=0,
        max_model_len=max_len, skip_tokenizer_init=True,
    )
    cache_config = CacheConfig(block_size=16, cache_dtype="auto")
    # Hybrid page sizes (528, 784, ...) may fail CacheConfig's validation.
    object.__setattr__(cache_config, "block_size", shape.page)
    cache_config.num_gpu_blocks = 1 << 20
    cache_config.num_cpu_blocks = 0
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_seqs, max_num_batched_tokens=65536,
        max_model_len=max_len, is_encoder_decoder=False,
        enable_chunked_prefill=True,
    )
    mc = model_config
    mc.get_num_layers = types.MethodType(lambda self: 1, mc)
    mc.get_sliding_window_for_layer = types.MethodType(
        lambda self, i: shape.window or None, mc)
    mc.get_sliding_window = types.MethodType(
        lambda self: shape.window or None, mc)
    mc.get_logits_soft_cap_for_layer = types.MethodType(lambda self, i: 0.0, mc)
    mc.get_sm_scale_for_layer = types.MethodType(
        lambda self, i: shape.d ** -0.5, mc)
    mc.get_num_attention_heads = types.MethodType(
        lambda self, parallel_config=None: shape.hq, mc)
    mc.get_num_kv_heads = types.MethodType(
        lambda self, parallel_config=None: shape.hkv, mc)
    mc.get_head_size = types.MethodType(lambda self: shape.d, mc)
    return VllmConfig(
        model_config=model_config, cache_config=cache_config,
        parallel_config=ParallelConfig(tensor_parallel_size=1),
        scheduler_config=scheduler_config, device_config=DeviceConfig(),
        load_config=LoadConfig(), compilation_config=CompilationConfig(),
    )


class Backends:
    """Builders and impls of both backends for one Shape (all windows)."""

    def __init__(self, shape: Shape, device, model: str | None, max_seqs: int):
        from vllm.config import set_current_vllm_config
        from vllm.v1.attention.backends.registry import AttentionBackendEnum
        from vllm.v1.kv_cache_interface import AttentionSpec

        self.shape = shape
        self.vllm_config = make_vllm_config(shape, model, max_seqs)
        self._set_config = set_current_vllm_config
        dtype = TORCH_DTYPE[shape.dtype]
        spec = AttentionSpec(block_size=shape.page, num_kv_heads=shape.hkv,
                             head_size=shape.d, dtype=dtype)
        self.builders, self.impls, self.classes = {}, {}, {}
        with self.ctx:
            for name in (RDNA, TRITON):
                cls = AttentionBackendEnum[name].get_class()
                self.classes[name] = cls
                self.builders[name] = cls.get_builder_cls()(
                    kv_cache_spec=spec, layer_names=["layer_0"],
                    vllm_config=self.vllm_config, device=device)
                self.impls[name] = cls.get_impl_cls()(
                    num_heads=shape.hq, head_size=shape.d,
                    scale=shape.d ** -0.5, num_kv_heads=shape.hkv,
                    alibi_slopes=None,
                    sliding_window=shape.window or None,
                    kv_cache_dtype="auto")
        self.rdna_threshold = getattr(self.builders[RDNA],
                                      "reorder_batch_threshold", None)

    @property
    def ctx(self):
        # set_current_vllm_config returns a single-use context manager.
        return self._set_config(self.vllm_config)

    def metadata(self, common, decode_m: int):
        out = {}
        with self.ctx:
            for name, b in self.builders.items():
                if name == RDNA and decode_m > 1:
                    # Spec decode: the scheduler's threshold is the drafts + 1.
                    b.reorder_batch_threshold = decode_m
                out[name] = b.build(common_prefix_len=0,
                                    common_attn_metadata=common)
                if name == RDNA:
                    b.reorder_batch_threshold = self.rdna_threshold
        return out


def make_common_md(reqs, page, device, shuffle: bool, seed: int):
    from vllm.v1.attention.backends.utils import CommonAttentionMetadata

    q_lens = [q for q, _ in reqs]
    kv_lens = [s for _, s in reqs]
    nblk = [-(-s // page) for s in kv_lens]
    total = sum(nblk)
    g = torch.Generator().manual_seed(seed)
    ids = torch.randperm(total, generator=g) if shuffle else torch.arange(total)
    bt = torch.zeros(len(reqs), max(nblk), dtype=torch.int32)
    off = 0
    for i, n in enumerate(nblk):
        bt[i, :n] = ids[off:off + n]
        off += n
    qsl = torch.zeros(len(reqs) + 1, dtype=torch.int32)
    qsl[1:] = torch.tensor(q_lens, dtype=torch.int32).cumsum(0)
    seq_lens = torch.tensor(kv_lens, dtype=torch.int32)
    ntok = int(qsl[-1])
    common = CommonAttentionMetadata(
        query_start_loc=qsl.to(device), query_start_loc_cpu=qsl,
        seq_lens=seq_lens.to(device), num_reqs=len(reqs),
        num_actual_tokens=ntok, max_query_len=max(q_lens),
        max_seq_len=max(kv_lens), block_table_tensor=bt.to(device),
        slot_mapping=torch.arange(ntok, dtype=torch.int64, device=device),
        causal=True, seq_lens_cpu_upper_bound=seq_lens,
    )
    return common, total


# --------------------------------------------------------------------------
# Work model (for the TFLOP/s and GB/s columns)
# --------------------------------------------------------------------------
def work(reqs, shape: Shape) -> tuple[float, float]:
    esz = 2
    w = shape.window
    flops = 0.0
    kv_tokens = 0
    ntok = 0
    for q, s in reqs:
        p0 = s - q
        pos = np.arange(p0, s, dtype=np.int64)
        vis = pos + 1
        if w:
            vis = np.minimum(vis, w)
        flops += 4.0 * shape.d * shape.hq * float(vis.sum())
        first = max(0, p0 - w + 1) if w else 0
        kv_tokens += s - first
        ntok += q
    nbytes = (kv_tokens * shape.hkv * 2 * shape.d * esz
              + 2 * ntok * shape.hq * shape.d * esz)
    return flops, float(nbytes)


# --------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------
class Sleeper:
    """Pre-queues work behind a GPU sleep so host overhead is not timed."""

    def __init__(self):
        self.ok = hasattr(torch.cuda, "_sleep")
        self.cycles_per_ms = 0.0
        if not self.ok:
            return
        try:
            torch.cuda._sleep(1000)
            torch.cuda.synchronize()
            vals = []
            for _ in range(3):
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                torch.cuda._sleep(5_000_000)
                b.record()
                torch.cuda.synchronize()
                vals.append(5_000_000 / max(a.elapsed_time(b), 1e-3))
            self.cycles_per_ms = float(np.median(vals))
        except Exception:  # noqa: BLE001
            self.ok = False

    def sleep_ms(self, ms: float):
        if self.ok and ms > 0:
            torch.cuda._sleep(int(min(ms, 200.0) * self.cycles_per_ms))


@dataclass
class Rot:
    qs: list
    kvs: list
    outs: list
    k_dummy: torch.Tensor
    v_dummy: torch.Tensor


def run_calls(impl, layer, md, rot: Rot, order: list[int], sleeper: Sleeper,
              host_ms: float, flush: torch.Tensor | None) -> list[float]:
    """Time each call in `order` (copy indices) with its own event pair."""
    times: list[float] = []
    chunk = 128
    for c0 in range(0, len(order), chunk):
        idx = order[c0:c0 + chunk]
        starts = [torch.cuda.Event(enable_timing=True) for _ in idx]
        ends = [torch.cuda.Event(enable_timing=True) for _ in idx]
        sleeper.sleep_ms(1.5 * host_ms * len(idx) + 1.0)
        for j, i in enumerate(idx):
            if flush is not None:
                flush.zero_()
            starts[j].record()
            impl.forward(layer, rot.qs[i], rot.k_dummy, rot.v_dummy,
                         rot.kvs[i], md, output=rot.outs[i])
            ends[j].record()
        torch.cuda.synchronize()
        times += [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)]
    return times


def stats(xs: list[float]) -> dict:
    a = np.asarray(xs)
    return dict(mean=float(a.mean()), median=float(np.median(a)),
                std=float(a.std()), min=float(a.min()), n=len(xs))


# --------------------------------------------------------------------------
# One cell
# --------------------------------------------------------------------------
def run_cell(cell: Cell, be: Backends, args, device, sleeper: Sleeper,
             budget_bytes: int, flush_buf) -> dict:
    sh = cell.shape
    dtype = TORCH_DTYPE[sh.dtype]
    row: dict = dict(region=cell.region, hq=sh.hq, hkv=sh.hkv, d=sh.d,
                     window=sh.window, page=sh.page, dtype=sh.dtype,
                     spec=cell.spec, batch=len(cell.reqs),
                     max_q=max(q for q, _ in cell.reqs),
                     max_kv=max(s for _, s in cell.reqs),
                     total_q=sum(q for q, _ in cell.reqs),
                     cold_mode=args.cold_mode)
    ntok = row["total_q"]
    common, nblocks = make_common_md(cell.reqs, sh.page, device,
                                     not args.contiguous_pages, args.seed)
    esz = 2
    kv_bytes = nblocks * sh.hkv * sh.page * 2 * sh.d * esz
    qo_bytes = 2 * ntok * sh.hq * sh.d * esz
    foot = kv_bytes + qo_bytes
    row["footprint_mb"] = round(foot / 2**20, 2)
    if foot > budget_bytes:
        row.update(status="skip_too_big",
                   reason=f"{foot / 2**30:.2f} GiB > budget")
        return row
    if args.cold_mode == "rotate":
        r = max(2, math.ceil(args.rotate_mb * 2**20 / foot))
        r = min(r, args.max_copies, budget_bytes // foot)
        r = max(r, 1)
    else:
        r = 1
    row["copies"] = r

    gen = torch.Generator(device=device).manual_seed(args.seed)
    rot = Rot(
        qs=[torch.randn(ntok, sh.hq, sh.d, device=device, dtype=dtype,
                        generator=gen) for _ in range(r)],
        kvs=[torch.empty(nblocks, sh.hkv, sh.page, 2 * sh.d, device=device,
                         dtype=dtype).normal_(generator=gen) for _ in range(r)],
        outs=[torch.empty(ntok, sh.hq, sh.d, device=device, dtype=dtype)
              for _ in range(r)],
        k_dummy=torch.zeros(ntok, sh.hkv, sh.d, device=device, dtype=dtype),
        v_dummy=torch.zeros(ntok, sh.hkv, sh.d, device=device, dtype=dtype),
    )
    layer = MockLayer(device)
    mds = be.metadata(common, cell.decode_m)
    rdna = be.impls[RDNA]
    flush = flush_buf if args.cold_mode == "flush" else None

    # Does the RDNA backend serve this call, and on which path?
    # Newer backends dropped prefill_calls; then the path follows the region.
    k0, f0 = rdna.kernel_calls, rdna.fallback_calls
    p0 = getattr(rdna, "prefill_calls", None)
    with be.ctx:
        rdna.forward(layer, rot.qs[0], rot.k_dummy, rot.v_dummy, rot.kvs[0],
                     mds[RDNA], output=rot.outs[0])
    torch.cuda.synchronize()
    if rdna.fallback_calls != f0 or rdna.kernel_calls == k0:
        row.update(status="rdna_fallback", reason=str(rdna._rejected))
        if not args.time_fallback:
            return row
    else:
        if (rdna.prefill_calls == p0 if p0 is not None
                else cell.region.startswith(("decode", "specdec"))):
            row["rdna_path"] = "decode"
        elif cell.region == "mixed" and getattr(mds[RDNA], "num_decodes", 0):
            row["rdna_path"] = "decode+prefill"
        else:
            row["rdna_path"] = "prefill"

    results: dict[str, list[float]] = {RDNA: [], TRITON: []}
    outs0: dict[str, torch.Tensor] = {}
    host_ms: dict[str, float] = {}
    n_calls: dict[str, int] = {}
    with be.ctx:
        # Warm-up (JIT, scratch) and an estimate of per-call GPU and host time.
        for name in (RDNA, TRITON):
            impl, md = be.impls[name], mds[name]
            # A full pass: every copy touched once before timing.
            warm = list(range(r)) if r >= 3 else [i % r for i in range(3)]
            # First call untimed: Triton JIT-compiles on it.
            impl.forward(layer, rot.qs[0], rot.k_dummy, rot.v_dummy,
                         rot.kvs[0], md, output=rot.outs[0])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in warm:
                impl.forward(layer, rot.qs[i], rot.k_dummy, rot.v_dummy,
                             rot.kvs[i], md, output=rot.outs[i])
            host_ms[name] = (time.perf_counter() - t0) * 1e3 / len(warm)
            torch.cuda.synchronize()
            est = stats(run_calls(impl, layer, md, rot, warm[:3], sleeper,
                                  host_ms[name], flush))["median"]
            n = max(args.min_calls, args.passes * r)
            n = min(n, max(args.floor_calls,
                           int(args.max_seconds * 1e6 / max(est, 1.0))))
            n_calls[name] = n
        n = min(n_calls.values())
        rounds = [(RDNA, TRITON), (TRITON, RDNA)] * ((args.rounds + 1) // 2)
        rounds = rounds[: args.rounds]
        per_round = max(1, n // args.rounds)
        start = 0
        for pair in rounds:
            order = [(start + i) % r for i in range(per_round)]
            for name in pair:
                results[name] += run_calls(be.impls[name], layer, mds[name],
                                           rot, order, sleeper,
                                           host_ms[name], flush)
            start += per_round
        # Numerics on copy 0.
        for name in (RDNA, TRITON):
            be.impls[name].forward(layer, rot.qs[0], rot.k_dummy, rot.v_dummy,
                                   rot.kvs[0], mds[name], output=rot.outs[0])
            outs0[name] = rot.outs[0].float().clone()
    torch.cuda.synchronize()

    a, b = outs0[RDNA], outs0[TRITON]
    diff = (a - b).abs()
    row["max_abs_diff"] = float(diff.max())
    row["mean_abs_diff"] = float(diff.mean())
    row["nan"] = int(not torch.isfinite(a).all())
    tol = 2e-2 if sh.dtype == "fp16" else 6e-2
    row["numerics_ok"] = int(row["max_abs_diff"] <= tol and not row["nan"])
    flops, nbytes = work(cell.reqs, sh)
    for name, tag in ((RDNA, "rdna"), (TRITON, "triton")):
        st = stats(results[name])
        for k in ("mean", "median", "std", "min"):
            row[f"{tag}_{k}_us"] = round(st[k], 3)
        row[f"{tag}_calls"] = st["n"]
        row[f"{tag}_host_us"] = round(host_ms[name] * 1e3, 1)
        row[f"{tag}_tflops"] = round(flops / (st["mean"] * 1e-6) / 1e12, 3)
        row[f"{tag}_gbps"] = round(nbytes / (st["mean"] * 1e-6) / 1e9, 1)
    row["speedup_mean"] = round(row["triton_mean_us"] / row["rdna_mean_us"], 4)
    row["speedup_median"] = round(
        row["triton_median_us"] / row["rdna_median_us"], 4)
    row.setdefault("status", "ok")
    return row


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
COLUMNS = [
    "arch", "region", "hq", "hkv", "d", "window", "page", "dtype", "spec",
    "batch", "max_q", "max_kv", "total_q", "status", "reason", "rdna_path",
    "cold_mode", "copies", "footprint_mb",
    "rdna_mean_us", "rdna_median_us", "rdna_std_us", "rdna_min_us",
    "triton_mean_us", "triton_median_us", "triton_std_us", "triton_min_us",
    "speedup_mean", "speedup_median", "rdna_tflops", "triton_tflops",
    "rdna_gbps", "triton_gbps", "rdna_calls", "triton_calls", "rdna_host_us",
    "triton_host_us", "max_abs_diff", "mean_abs_diff", "nan", "numerics_ok",
    "key", "time",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(PRESETS), default="quick")
    p.add_argument("--regions", default=",".join(REGIONS),
                   help="comma list of " + ",".join(REGIONS))
    p.add_argument("--dtypes", default="fp16,bf16")
    p.add_argument("--head-dims", default="", help="e.g. 128,256 (default all)")
    p.add_argument("--shapes", default="",
                   help="Hq/Hkv/D list, e.g. 32/8/128,16/2/256 (default all)")
    p.add_argument("--windows", default="",
                   help="window list, 0 = full causal (default all)")
    p.add_argument("--pages", default="", help="page sizes (default all)")
    p.add_argument("--out", default="results/ab.csv")
    p.add_argument("--tables-from", default=os.environ.get("RDNA_TABLES_FROM", ""),
                   help="tuning workspace whose csrc/rocm tables (and kernel, as JIT "
                   "builds) ROCM_RDNA_ATTN uses instead of the installed _C's "
                   "(env RDNA_TABLES_FROM)")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--list", action="store_true", help="print cells and exit")
    p.add_argument("--limit", type=int, default=0, help="first N cells only")
    p.add_argument("--shard", default="0/1", help="i/n: every n-th cell from i")
    p.add_argument("--cold-mode", choices=("rotate", "flush", "warm"),
                   default="rotate")
    p.add_argument("--rotate-mb", type=float, default=512.0,
                   help="rotation footprint per backend (MiB)")
    p.add_argument("--flush-mb", type=float, default=512.0)
    p.add_argument("--max-copies", type=int, default=512)
    p.add_argument("--min-calls", type=int, default=100,
                   help="timed calls per backend per cell (at least)")
    p.add_argument("--passes", type=int, default=2,
                   help="at least this many passes over the rotation")
    p.add_argument("--floor-calls", type=int, default=20,
                   help="never fewer timed calls per backend")
    p.add_argument("--max-seconds", type=float, default=3.0,
                   help="GPU time cap per backend per cell")
    p.add_argument("--rounds", type=int, default=4,
                   help="ABBA rounds the calls are split into")
    p.add_argument("--mem-frac", type=float, default=0.75,
                   help="fraction of free GPU memory the rotation may use")
    p.add_argument("--contiguous-pages", action="store_true",
                   help="unshuffled block tables (default: random page order)")
    p.add_argument("--time-fallback", action="store_true",
                   help="time cells the RDNA backend hands to Triton anyway")
    p.add_argument("--hf-model", default=None,
                   help="model for ModelConfig if the config-only dummy fails")
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def filter_cells(cells: list[Cell], args) -> list[Cell]:
    def ints(s):
        return {int(x) for x in s.split(",") if x.strip()} if s else None

    regions = set(args.regions.split(","))
    dtypes = set(args.dtypes.split(","))
    hdims, wins, pages = ints(args.head_dims), ints(args.windows), ints(args.pages)
    shapes = ({tuple(int(v) for v in s.split("/")) for s in args.shapes.split(",")}
              if args.shapes else None)
    out = []
    for c in cells:
        s = c.shape
        if c.region not in regions or s.dtype not in dtypes:
            continue
        if hdims and s.d not in hdims or wins is not None and s.window not in wins:
            continue
        if pages and s.page not in pages:
            continue
        if shapes and (s.hq, s.hkv, s.d) not in shapes:
            continue
        out.append(c)
    i, n = (int(x) for x in args.shard.split("/"))
    out = [c for k, c in enumerate(out) if k % n == i]
    return out[: args.limit] if args.limit else out


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("no GPU visible")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]

    if args.tables_from:
        # Rows from a tuning workspace's csrc/rocm headers, run as JIT builds
        # of that workspace's kernel: new or retuned rows without rebuilding
        # vLLM (see the workspace's tools/tables.py).
        ws = os.path.abspath(args.tables_from)
        sys.path.insert(0, os.path.join(ws, "benchmarks/attention_benchmarks"))
        sys.path.insert(0, os.path.join(ws, "benchmarks/kernels/rocm_rdna_hip_attn/tools"))
        os.environ["RDNA_TABLES"] = "headers"
        import jit
        import tables

        tables.install()
        jit.install()

    builds = discover_builds()
    if not any(builds[:3]):
        sys.exit(f"_rocm_C has no RDNA attention builds for {arch}: is this "
                 "vLLM built with the ROCM_RDNA_ATTN kernels for this GPU?")
    cells = filter_cells(build_cells(PRESETS[args.preset], builds), args)
    if args.list:
        for c in cells:
            print(f"{c.region:15s} {c.shape.name:28s} {c.spec}")
        by = {}
        for c in cells:
            by[c.region] = by.get(c.region, 0) + 1
        print(f"\n{len(cells)} cells on {arch}: {by}")
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done: set[str] = set()
    if os.path.exists(args.out) and not args.no_resume:
        with open(args.out) as f:
            done = {r["key"] for r in csv.DictReader(f)}
    marker = args.out + ".inprogress"
    crashed = None
    if os.path.exists(marker):
        with open(marker) as f:
            crashed = f.read().strip()
    new_file = not os.path.exists(args.out) or args.no_resume
    fh = open(args.out, "w" if args.no_resume else "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
    if new_file:
        writer.writeheader()

    def write(row):
        row["arch"], row["time"] = arch, time.strftime("%Y-%m-%d %H:%M:%S")
        writer.writerow(row)
        fh.flush()

    if crashed and crashed not in done:
        c = next((c for c in cells if c.key == crashed), None)
        if c is not None:
            write(dict(region=c.region, hq=c.shape.hq, hkv=c.shape.hkv,
                       d=c.shape.d, window=c.shape.window, page=c.shape.page,
                       dtype=c.shape.dtype, spec=c.spec, status="crashed",
                       reason="process died in this cell", key=c.key))
            done.add(crashed)
    with contextlib.suppress(FileNotFoundError):
        os.remove(marker)

    todo = [c for c in cells if c.key not in done]
    print(f"{arch}: {len(cells)} cells, {len(cells) - len(todo)} done, "
          f"{len(todo)} to run -> {args.out}", flush=True)
    sleeper = Sleeper()
    if not sleeper.ok:
        print("WARNING: torch.cuda._sleep unavailable; host launch overhead "
              "may leak into the timing of very short calls", flush=True)
    # Ramp the GPU clocks up before the first cell (~1 s of matmuls).
    x = torch.randn(4096, 4096, device=device, dtype=torch.float16)
    t_end = time.time() + 1.0
    while time.time() < t_end:
        for _ in range(20):
            x = (x @ x).clamp_(-1, 1)
        torch.cuda.synchronize()
    del x
    free, _ = torch.cuda.mem_get_info(device)
    flush_buf = None
    if args.cold_mode == "flush":
        flush_buf = torch.empty(int(args.flush_mb * 2**20), dtype=torch.uint8,
                                device=device)
        free -= flush_buf.numel()
    budget = int(free * args.mem_frac)

    backends: dict[Shape, Backends] = {}
    log = open(args.out + ".errors.log", "a")
    if todo:
        # Burn-in: the first timed cell of a process is sometimes slow on
        # gfx1201 (seen on the RDNA backend); run it once and discard it.
        with contextlib.suppress(Exception):
            backends[todo[0].shape] = Backends(todo[0].shape, device,
                                               args.hf_model, args.max_num_seqs)
            run_cell(todo[0], backends[todo[0].shape], args, device, sleeper,
                     budget, flush_buf)
        torch.cuda.empty_cache()
    t_start = time.time()
    for n, c in enumerate(todo, 1):
        with open(marker, "w") as f:
            f.write(c.key)
        try:
            if c.shape not in backends:
                backends.clear()  # one shape alive at a time
                torch.cuda.empty_cache()
                backends[c.shape] = Backends(c.shape, device, args.hf_model,
                                             args.max_num_seqs)
            row = run_cell(c, backends[c.shape], args, device, sleeper, budget,
                           flush_buf)
        except torch.OutOfMemoryError:
            row = dict(status="oom", reason="torch OOM")
        except Exception as e:  # noqa: BLE001
            row = dict(status="error", reason=f"{type(e).__name__}: {e}"[:300])
            log.write(f"== {c.key}\n{traceback.format_exc()}\n")
            log.flush()
        base = dict(region=c.region, hq=c.shape.hq, hkv=c.shape.hkv,
                    d=c.shape.d, window=c.shape.window, page=c.shape.page,
                    dtype=c.shape.dtype, spec=c.spec, key=c.key)
        row = {**base, **row}
        write(row)
        torch.cuda.empty_cache()
        el = time.time() - t_start
        eta = el / n * (len(todo) - n)
        msg = row["status"]
        if row["status"] == "ok":
            msg = (f"rdna {row['rdna_mean_us']:9.1f}us  triton "
                   f"{row['triton_mean_us']:9.1f}us  x{row['speedup_mean']:.2f}"
                   f"{'' if row['numerics_ok'] else '  NUMERICS!'}")
        elif row.get("reason"):
            msg += f" ({row['reason']})"
        print(f"[{n}/{len(todo)} eta {eta / 60:.0f}m] {c.region:14s} "
              f"{c.shape.name:28s} {c.spec:24s} {msg}", flush=True)
    with contextlib.suppress(FileNotFoundError):
        os.remove(marker)
    fh.close()
    print(f"done in {(time.time() - t_start) / 60:.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
