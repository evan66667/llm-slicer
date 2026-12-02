"""Phase diagram of LLM slicing under growing context length.

The optimal (tp, pp) is **not** a fixed answer for a cluster. As ``seq_len``
grows, attention FLOPs grow as O(seq^2) while TP all-reduce traffic only grows
as O(seq). Past a critical context length the compute saved by sharding with
tensor parallelism starts to outweigh its communication cost, and the planner
flips from a PP-heavy plan to a TP-heavy plan.

This module makes that "phase transition" observable: sweep context lengths,
report where the optimal plan changes, report how much of the per-layer FLOPs
is quadratic attention at that boundary, and binary-search the context length
at which the cluster runs out of memory entirely.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .cost_model import DeviceSpec, ModelSpec, attention_flops
from .planner import Plan, search


@dataclass
class PhasePoint:
    """Best plan found at one context length (``plan is None`` means OOM)."""

    seq_len: int
    plan: Optional[Plan]

    @property
    def feasible(self) -> bool:
        return self.plan is not None

    @property
    def key(self) -> Optional[Tuple[int, int]]:
        return (self.plan.tp, self.plan.pp) if self.plan else None


def sweep(spec: ModelSpec, devices: List[DeviceSpec], seq_list: List[int],
          batch: int = 1, micro_batches: int = 8) -> List[PhasePoint]:
    """Scan context lengths and keep the optimal plan at each one."""
    points = []
    for seq in seq_list:
        plans = search(spec, devices, batch=batch, seq_len=seq,
                       micro_batches=micro_batches)
        points.append(PhasePoint(seq, plans[0] if plans else None))
    return points


def phase_shifts(points: List[PhasePoint]) -> List[dict]:
    """Adjacent feasible points whose optimal ``(tp, pp)`` differs."""
    shifts = []
    prev: Optional[PhasePoint] = None
    for pt in points:
        if not pt.feasible:
            prev = None
            continue
        if prev is not None and pt.key != prev.key:
            shifts.append({
                "seq_before": prev.seq_len,
                "seq_after": pt.seq_len,
                "from": prev.key,
                "to": pt.key,
            })
        prev = pt
    return shifts


def attention_share(spec: ModelSpec, seq_len: int, batch: int = 1) -> float:
    """Fraction of per-layer FLOPs spent in O(seq^2) attention."""
    linear = 2.0 * spec.params_per_layer * batch * seq_len
    attn = attention_flops(spec, batch, seq_len)
    return attn / (linear + attn)


def max_context(spec: ModelSpec, devices: List[DeviceSpec], batch: int = 1,
                micro_batches: int = 8, lo: int = 256,
                hi: int = 1 << 21) -> int:
    """Largest seq_len at which any slicing plan still fits (feasibility is monotone)."""
    if not search(spec, devices, batch, lo, micro_batches):
        return 0
    if search(spec, devices, batch, hi, micro_batches):
        return hi  # still fits at the search ceiling
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if search(spec, devices, batch, mid, micro_batches):
            lo = mid
        else:
            hi = mid - 1
    return lo
