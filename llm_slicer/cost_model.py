"""Cost model for large-model slicing.

Everything is derived from first principles:
  * weights per layer  = parameter count * dtype bytes
  * KV cache           = 2 * kv_heads * head_dim * dtype * layers * batch * seq
  * activations        = batch * seq * hidden * dtype
  * TP all-reduce      = 2 * (tp - 1) / tp * activation bytes
"""

from dataclasses import dataclass

GIB = 1024 ** 3


@dataclass(frozen=True)
class ModelSpec:
    """Static description of a decoder-only transformer."""

    name: str
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    intermediate: int
    vocab: int = 32000
    dtype_bytes: int = 2  # bf16 / fp16

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def attn_params(self) -> int:
        kv_dim = self.kv_heads * self.head_dim
        # q, o are hidden x hidden; k, v are hidden x kv_dim
        return 2 * self.hidden * self.hidden + 2 * self.hidden * kv_dim

    @property
    def mlp_params(self) -> int:
        # SwiGLU: gate / up / down
        return 3 * self.hidden * self.intermediate

    @property
    def params_per_layer(self) -> int:
        return self.attn_params + self.mlp_params

    def total_params(self) -> int:
        return self.layers * self.params_per_layer + 2 * self.vocab * self.hidden

    @property
    def weight_bytes_per_layer(self) -> int:
        return self.params_per_layer * self.dtype_bytes


@dataclass(frozen=True)
class DeviceSpec:
    """A single accelerator.

    bandwidth_gbps: per-device interconnect bandwidth in GB/s (NVLink / PCIe).
    tflops:         *effective* dense compute throughput (not peak marketing number).
    """

    name: str
    vram_gb: float
    bandwidth_gbps: float
    tflops: float


def kv_cache_bytes(spec: ModelSpec, layers: int, batch: int, seq_len: int) -> int:
    per_token_per_layer = 2 * spec.kv_heads * spec.head_dim * spec.dtype_bytes
    return per_token_per_layer * layers * batch * seq_len


def activation_bytes(spec: ModelSpec, batch: int, seq_len: int) -> int:
    """Hidden-state traffic at a TP all-reduce boundary (single message)."""
    return batch * seq_len * spec.hidden * spec.dtype_bytes


def attention_flops(spec: ModelSpec, batch: int, seq_len: int) -> float:
    """Causal self-attention FLOPs for ONE layer.

    QK^T and AV are both O(seq^2 * hidden); the causal mask halves the work, so
    the total is ~2 * batch * seq^2 * hidden. This quadratic term is what makes
    long-context prefill behave very differently from short prompts: at seq=2k
    it is negligible next to the linear matmul cost, but past ~64k it dominates.
    """
    return 2.0 * batch * seq_len * seq_len * spec.hidden


def tp_allreduce_bytes(spec: ModelSpec, tp: int, batch: int, seq_len: int) -> float:
    """Ring all-reduce volume: 2 * (n - 1) / n * message."""
    if tp <= 1:
        return 0.0
    return 2.0 * (tp - 1) / tp * activation_bytes(spec, batch, seq_len)


# ---- A few reference model shapes -------------------------------------------

LLAMA2_7B = ModelSpec("LLaMA-2-7B", layers=32, hidden=4096, heads=32,
                      kv_heads=32, intermediate=11008)
LLAMA2_13B = ModelSpec("LLaMA-2-13B", layers=40, hidden=5120, heads=40,
                       kv_heads=40, intermediate=13824)
LLAMA2_70B = ModelSpec("LLaMA-2-70B", layers=80, hidden=8192, heads=64,
                       kv_heads=8, intermediate=28672)
GPT3_175B = ModelSpec("GPT-3-175B", layers=96, hidden=12288, heads=96,
                      kv_heads=8, intermediate=32768)


# ---- A few reference devices ------------------------------------------------

A100_80G = DeviceSpec("A100-80G", vram_gb=80, bandwidth_gbps=600, tflops=312)
A6000_48G = DeviceSpec("A6000-48G", vram_gb=48, bandwidth_gbps=32, tflops=77)
RTX4090_24G = DeviceSpec("RTX4090-24G", vram_gb=24, bandwidth_gbps=32, tflops=165)
V100_32G = DeviceSpec("V100-32G", vram_gb=32, bandwidth_gbps=300, tflops=125)
