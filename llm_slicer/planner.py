"""Heterogeneity-aware slice planner.

Given a model and a bag of *different* devices, find (tp, pp, dp) plus a
per-stage layer allocation that minimises pipeline latency subject to a
per-device memory budget.

Why heterogeneity matters
-------------------------
A cluster of 4x A100-80G + 4x A6000-48G has ~4x throughput asymmetry, but
most tutorials split layers evenly (`layers // pp`). The slow stage then
becomes the bottleneck and every other GPU idles. The planner below allocates
layers proportional to each stage's throughput, which is what turns a 2.5x
idle-time loss into near-linear scaling.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional

from .cost_model import (
    DeviceSpec,
    ModelSpec,
    GIB,
    activation_bytes,
    attention_flops,
    kv_cache_bytes,
    tp_allreduce_bytes,
)

# Fixed runtime overhead per device (CUDA context, allocator fragmentation...)
_RUNTIME_OVERHEAD_GB = 1.5
# Usable fraction of VRAM before OOM risk.
_VRAM_UTIL = 0.90


@dataclass
class Plan:
    tp: int
    pp: int
    dp: int
    layers: List[int]                 # layers per stage (per replica)
    stage_devices: List[List[DeviceSpec]]
    stage_mem_gb: List[float]         # peak per-device memory per stage
    stage_time_ms: List[float]        # per-microbatch stage latency
    total_ms: float                   # pipeline makespan for all microbatches
    feasible: bool
    reason: str = ""

    def summary(self) -> str:
        devs = " | ".join("+".join(d.name for d in s) for s in self.stage_devices)
        return (f"tp={self.tp} pp={self.pp} dp={self.dp} "
                f"layers={self.layers} mem={[round(m, 1) for m in self.stage_mem_gb]}GB "
                f"stage={[round(t, 1) for t in self.stage_time_ms]}ms "
                f"total={round(self.total_ms, 1)}ms  [{devs}]")


def divisors(n: int) -> List[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def split_proportional(total: int, weights: List[float]) -> List[int]:
    """Integer split of `total` items proportional to `weights`, each >= 1."""
    if len(weights) > total:
        return []
    s = sum(weights) or float(len(weights))
    raw = [total * w / s for w in weights]
    out = [max(1, int(math.floor(r))) for r in raw]
    while sum(out) > total:
        i = out.index(max(out))
        if out[i] <= 1:
            break
        out[i] -= 1
    while sum(out) < total:
        i = max(range(len(out)), key=lambda k: raw[k] - out[k])
        out[i] += 1
    return out


def balance_stages(devices: List[DeviceSpec], pp: int) -> List[List[DeviceSpec]]:
    """LPT-style bin packing: spread devices over `pp` stages with balanced VRAM."""
    if pp == 1:
        return [list(devices)]
    bins: List[List[DeviceSpec]] = [[] for _ in range(pp)]
    load = [0.0] * pp
    for dev in sorted(devices, key=lambda d: d.vram_gb, reverse=True):
        i = min(range(pp), key=lambda k: load[k])
        bins[i].append(dev)
        load[i] += dev.vram_gb
    return bins


def _stage_throughput(stage: List[DeviceSpec]) -> float:
    """Tokens/s proxy: tp * slowest device (a stage waits on its weakest link)."""
    return len(stage) * min(d.tflops for d in stage)


def stage_memory_gb(spec: ModelSpec, stage: List[DeviceSpec], layers: int,
                    batch: int, seq_len: int) -> float:
    tp = len(stage)
    weights = layers * spec.weight_bytes_per_layer / tp / GIB
    kv = kv_cache_bytes(spec, layers, batch, seq_len) / max(1, min(tp, spec.kv_heads)) / GIB
    act = 4.0 * activation_bytes(spec, batch, seq_len) / tp / GIB
    return weights + kv + act + _RUNTIME_OVERHEAD_GB


def stage_time_ms(spec: ModelSpec, stage: List[DeviceSpec], layers: int,
                  batch: int, seq_len: int) -> float:
    tp = len(stage)
    slowest = min(d.tflops for d in stage)
    bw = min(d.bandwidth_gbps for d in stage)
    tokens = batch * seq_len

    # Linear matmul FLOPs (weights) + quadratic attention FLOPs (long context).
    linear = 2.0 * spec.params_per_layer * tokens
    attn = attention_flops(spec, batch, seq_len)
    flops = (linear + attn) * layers / tp
    compute_ms = flops / (slowest * 1e12) * 1000.0

    vol = tp_allreduce_bytes(spec, tp, batch, seq_len) * layers
    comm_ms = vol / (bw * 1e9) * 1000.0
    return compute_ms + comm_ms


def evaluate(spec: ModelSpec, stages: List[List[DeviceSpec]], layers: List[int],
             batch: int, seq_len: int, micro_batches: int) -> Plan:
    tp = len(stages[0])
    pp = len(stages)
    mems, times = [], []
    feasible, reason = True, ""
    for stage, n in zip(stages, layers):
        mem = stage_memory_gb(spec, stage, n, batch, seq_len)
        mems.append(mem)
        times.append(stage_time_ms(spec, stage, n, batch, seq_len))
        cap = _VRAM_UTIL * min(d.vram_gb for d in stage)
        if mem > cap:
            feasible = False
            reason = f"stage OOM: need {mem:.1f}GB > usable {cap:.1f}GB"

    # 1F1B pipeline: makespan = (m + pp - 1) * slowest stage
    total = (micro_batches + pp - 1) * max(times)
    return Plan(tp=tp, pp=pp, dp=1, layers=layers, stage_devices=stages,
                stage_mem_gb=mems, stage_time_ms=times, total_ms=total,
                feasible=feasible, reason=reason)


def plan_uniform(spec: ModelSpec, devices: List[DeviceSpec], tp: int, pp: int,
                 batch: int, seq_len: int, micro_batches: int = 8) -> Plan:
    """Baseline: contiguous device grouping + evenly split layers."""
    stages = [devices[i * tp:(i + 1) * tp] for i in range(pp)]
    base = spec.layers // pp
    layers = [base] * pp
    for i in range(spec.layers - base * pp):
        layers[i] += 1
    return evaluate(spec, stages, layers, batch, seq_len, micro_batches)


def plan_hetero(spec: ModelSpec, devices: List[DeviceSpec], tp: int, pp: int,
                batch: int, seq_len: int, micro_batches: int = 8) -> Plan:
    """Heterogeneity-aware grouping + throughput-proportional layer split."""
    stages = balance_stages(devices, pp)
    for st in stages:
        if len(st) != tp:
            return Plan(tp, pp, 1, [], stages, [], [], float("inf"), False,
                        "unbalanced device grouping")
    weights = [_stage_throughput(st) for st in stages]
    layers = split_proportional(spec.layers, weights)
    if not layers:
        return Plan(tp, pp, 1, layers, stages, [], [], float("inf"), False,
                    "not enough layers for pp")
    return evaluate(spec, stages, layers, batch, seq_len, micro_batches)


def search(spec: ModelSpec, devices: List[DeviceSpec], batch: int = 1,
           seq_len: int = 2048, micro_batches: int = 8) -> List[Plan]:
    """Enumerate every valid (tp, pp, dp) and return feasible plans, best first."""
    n = len(devices)
    plans: List[Plan] = []
    for pp in divisors(n):
        for tp in divisors(n // pp):
            dp = n // (tp * pp)
            if dp < 1:
                continue
            plan = plan_hetero(spec, devices, tp, pp, batch, seq_len, micro_batches)
            plan.dp = dp
            plans.append(plan)
    feasible = [p for p in plans if p.feasible]
    feasible.sort(key=lambda p: p.total_ms)
    return feasible


def best(spec: ModelSpec, devices: List[DeviceSpec], **kw) -> Optional[Plan]:
    plans = search(spec, devices, **kw)
    return plans[0] if plans else None
