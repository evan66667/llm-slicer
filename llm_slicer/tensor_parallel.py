"""A small, dependency-light proof that tensor-parallel slicing is lossless.

We re-implement the SwiGLU MLP block (LLaMA / PaLM style) with numpy:

    h = silu(x @ W1) * (x @ W3)
    y = h @ W2

Column-parallel (W1, W3 split on the output dim) needs no communication before
the elementwise activation, because silu and multiply are elementwise. The
row-parallel output projection (W2 split on the input dim) produces partial
sums that are combined by one all-reduce. That is exactly the Megatron-LM
scheme, so the numerical check below validates the real algorithm, not a toy.
"""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


def silu(x: np.ndarray) -> np.ndarray:
    return x * (1.0 / (1.0 + np.exp(-x)))


def reference_mlp(x: np.ndarray, w1: np.ndarray, w3: np.ndarray,
                  w2: np.ndarray) -> np.ndarray:
    h = silu(x @ w1) * (x @ w3)
    return h @ w2


@dataclass
class CommStats:
    rank_bytes: int          # all-gather of h, per rank
    allreduce_bytes: int     # all-reduce of the output, per rank


def tp_mlp(x: np.ndarray, w1: np.ndarray, w3: np.ndarray, w2: np.ndarray,
           tp: int) -> Tuple[np.ndarray, CommStats]:
    """Run the MLP block as `tp` tensor-parallel ranks, then re-assemble."""
    if tp < 1:
        raise ValueError("tp must be >= 1")
    ffn = w1.shape[1]
    if ffn % tp != 0:
        raise ValueError(f"ffn={ffn} not divisible by tp={tp}")

    w1_parts = np.split(w1, tp, axis=1)   # (hidden, ffn/tp)
    w3_parts = np.split(w3, tp, axis=1)
    w2_parts = np.split(w2, tp, axis=0)   # (ffn/tp, hidden)

    partials = []
    for i in range(tp):
        hi = silu(x @ w1_parts[i]) * (x @ w3_parts[i])  # (tokens, ffn/tp)
        partials.append(hi @ w2_parts[i])               # (tokens, hidden)

    y = partials[0]
    for p in partials[1:]:
        y = y + p                                        # all-reduce(sum)

    tokens, hidden = x.shape[0], x.shape[1]
    stats = CommStats(rank_bytes=tokens * ffn * 2,
                      allreduce_bytes=tokens * hidden * 2 * (tp - 1))
    return y, stats


def verify(tp: int, tokens: int = 64, hidden: int = 512, ffn: int = 1376,
           seed: int = 0) -> dict:
    """Compare TP output against a single-device reference."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((tokens, hidden)).astype(np.float32)
    w1 = rng.standard_normal((hidden, ffn)).astype(np.float32) * 0.02
    w3 = rng.standard_normal((hidden, ffn)).astype(np.float32) * 0.02
    w2 = rng.standard_normal((ffn, hidden)).astype(np.float32) * 0.02

    ref = reference_mlp(x, w1, w3, w2)
    got, stats = tp_mlp(x, w1, w3, w2, tp)

    weight_mb_full = (w1.size + w3.size + w2.size) * 4 / 1024 ** 2
    return {
        "tp": tp,
        "max_abs_err": float(np.max(np.abs(ref - got))),
        "rel_err": float(np.max(np.abs(ref - got)) / (np.max(np.abs(ref)) + 1e-12)),
        "weight_mb_per_rank": round(weight_mb_full / tp, 3),
        "allgather_kb_per_rank": round(stats.rank_bytes / 1024, 1),
        "allreduce_kb_total": round(stats.allreduce_bytes / 1024, 1),
    }


def run_matrix(tp_list: List[int] = (1, 2, 4, 8)) -> List[dict]:
    return [verify(tp) for tp in tp_list]
