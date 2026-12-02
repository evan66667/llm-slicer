# LLM-Slicer · 大模型切分规划器

> 一个**零依赖**（仅需 Python + numpy）的大模型切分（Model Slicing）规划与验证工具：
> 给定模型规格和一堆**型号不同、显存不一、算力不同**的 GPU，自动搜索 `(tp, pp, dp)` 组合，
> 按**每级流水线吞吐量**分配层数，在显存约束下求出最小流水线延迟的方案；
> 并用 numpy 复现 Megatron 的**列并行 + 行并行**，在 CPU 上验证张量并行是**数值无损**的。

这不是训练框架，也不做真实多卡 benchmark。它是一个**代价模型 + 规划器 + 数值正确性证明**的
教学/工程原型，所有数字都可以在仓库里一条命令复现。

---

## 为什么要做这个

业界讲大模型切分，通常甩出三个词：数据并行（DP）、张量并行（TP）、流水线并行（PP）。
但真实集群经常是**异构混插**的：几块 A100-80G、几块 A6000-48G、再加几块消费卡。
大多数教程按 `layers // pp` 平均分层，于是最慢的那级流水线成为瓶颈，其它卡全在等。

本项目把「**每级分多少层**」这件事从拍脑袋变成可计算的：

- 先用 **LPT（Longest Processing Time）** 贪心按显存把异构卡装进 `pp` 个 stage；
- 再按每级吞吐量 `tp × min(TFLOPS)` **成比例分配层数**，让每级耗时尽量相等；
- 搜索所有可行的 `(tp, pp)` 组合，按流水线 makespan 排序。

实测：4×A100-80G + 4×A6000-48G 跑 GPT-3-175B，异构感知分层比均匀分层快 **2.40×**。

---

## 核心概念与公式

### 显存四本账

```
权重     = 每层参数量 × dtype 字节数 × 层数 / TP
KV Cache = 2 × kv_heads × head_dim × dtype × 层数 × batch × seq_len
激活     = batch × seq_len × hidden × dtype × buffer 系数
运行时   = CUDA context / 显存碎片（固定约 1.5 GB/卡）
```

四者之和必须 **≤ 0.90 × 单卡显存**，否则判为 OOM 不可行。

### 张量并行的通信量（Ring all-reduce）

```
all-reduce 量 = 2 × (n − 1) / n × message
message       = batch × seq_len × hidden × dtype
```

`n` 是 TP 度。TP 越大每卡权重越小，但 all-reduce 量随之上升——这就是**混插集群里 TP 往往不是最优**的原因。

### 流水线气泡

```
makespan = (micro_batches + pp − 1) × 最慢一级的耗时
气泡率   = (pp − 1) / (micro_batches + pp − 1)
```

---

## 项目结构

```
llm-slicer/
├── llm_slicer/
│   ├── cost_model.py       # ModelSpec / DeviceSpec + 显存与通信代价公式
│   ├── planner.py          # 异构感知切分规划器（LPT + 吞吐比例分层 + 全组合搜索）
│   └── tensor_parallel.py  # numpy 复现 SwiGLU MLP 的列并行 + 行并行，验证数值无损
├── tests/
│   └── test_slicer.py      # unittest：分层比例 / 70B 显存可行性 / 异构加速比 / TP 误差
├── demo.py                 # 一键跑出 README 里所有实验数据
└── README.md
```

---

## 快速开始

```bash
# 环境：Python 3.10+，numpy
pip install numpy

# 跑完整 demo（显存四本账 / 三种硬件场景 / 异构 vs 均匀 / TP 数值验证）
python demo.py

# 跑单元测试
python -m unittest discover -s tests -v
```

### 作为库调用

```python
from llm_slicer import LLAMA2_70B, GPT3_175B, A100_80G, A6000_48G, search, best

devices = [A100_80G] * 4 + [A6000_48G] * 4
plan = best(GPT3_175B, devices, batch=1, seq_len=2048, micro_batches=8)

print(plan.tp, plan.pp, plan.dp)       # 最优并行度
print(plan.layers)                     # 每级分配的层数
print(plan.stage_mem_gb)               # 每级单卡峰值显存
print(plan.total_ms)                   # 流水线总延迟(ms)
print(plan.summary())                  # 一行摘要
```

---

## 实验数据

> 以下所有数字来自 `python demo.py` 的实际输出，参数：`batch=1, seq_len=2048, micro_batches=8`，
> 显存利用率上限 90%。**属于代价模型估算，非真实 GPU 实测**；TP 正确性在 CPU/numpy 上验证。

### 1. 显存四本账（LLaMA-2-70B，69.0B 参数，bf16）

| 项目 | 大小 |
|------|------|
| 权重 | 127.5 GB |
| KV Cache（2k 上下文） | 0.62 GB |
| 激活（4× buffer） | 0.12 GB |
| **合计** | **128.2 GB** |
| 单张 A100-80G 可用（90%） | 72.0 GB → **放不下** |

### 2. 三种典型硬件组合的自动规划

**同构 8×A100-80G / LLaMA-2-70B**

| 方案 | 单卡显存 | 单级耗时 | 总延迟 |
|------|----------|----------|--------|
| **tp=8 pp=1** | 17.5 GB | 120.2 ms | **961.3 ms** ← 最优 |
| tp=4 pp=2 | — | — | 1041.2 ms |
| tp=2 pp=4 | — | — | 1247.9 ms |
| tp=1 pp=8 | — | — | 1684.9 ms |

同构 + 高带宽 NVLink 时，TP 越大越好：通信便宜、并行度高。

**混插 4×A100-80G + 4×A6000-48G / GPT-3-175B**

| 方案 | 分层 | 总延迟 |
|------|------|--------|
| **tp=1 pp=8** | [19,19,19,19, 5,5,5,5] | **6124.5 ms** ← 最优 |
| tp=4 pp=2 | — | 9838.5 ms |
| tp=8 pp=1 | — | 9953.3 ms |
| tp=2 pp=4 | — | 11194.4 ms |

关键洞察：A6000 只有 32 GB/s PCIe 带宽，跨卡 TP all-reduce 极贵，规划器**主动避开 TP**，选择 `tp=1 pp=8`。

**消费级 8×RTX4090-24G / LLaMA-2-70B**

| 方案 | 总延迟 |
|------|--------|
| **tp=4 pp=2** | **2477.9 ms** ← 最优 |
| tp=2 pp=4 | 2567.1 ms |
| tp=8 pp=1 | 2873.7 ms |
| tp=1 pp=8 | 3186.1 ms |

### 3. 异构感知 vs 均匀切分（GPT-3-175B，4×A100 + 4×A6000，tp=1 pp=8）

| 策略 | 每级层数 | 每级耗时 | 总延迟 |
|------|----------|----------|--------|
| 均匀分层 + 连续分组 | [12]×8 | [241.8×4, 979.9×4] ms | 14698.8 ms |
| **异构感知（本项目）** | [19,19,19,19, 5,5,5,5] | 相对均衡 | **6124.5 ms** |

**加速比 2.40×** —— 同样 8 块卡，只因分层策略不同。

### 4. TP 数值验证（numpy，tokens=64，hidden=512，ffn=1376）

| tp | max_abs_err | 相对误差 | 权重/卡(MB) | all-gather/卡(KB) | all-reduce/卡(KB) |
|----|-------------|----------|-------------|-------------------|-------------------|
| 1 | 0.000e+00 | 0.000e+00 | 8.06 | 172.0 | 0.0 |
| 2 | 1.937e-07 | 5.137e-07 | 4.03 | 172.0 | 64.0 |
| 4 | 1.937e-07 | 5.137e-07 | 2.02 | 172.0 | 192.0 |
| 8 | 2.086e-07 | 5.532e-07 | 1.01 | 172.0 | 448.0 |

`tp=8` 时每卡权重降到 1/8，而误差始终在 float32 舍入量级（~1e-7）——**张量并行是数值无损的**。

---

## 算法要点

### LPT 分组（按显存平衡装 stage）

把异构卡按显存**降序**依次放进当前负载最小的 stage，近似「最长处理时间优先」装箱，
保证每个 stage 的总显存尽量接近，避免小显存卡先爆。

### 吞吐比例分层（消除木桶效应）

```
stage 吞吐量  = len(stage) × min(TFLOPS)
每级层数      = split_proportional(总层数, 各级吞吐量)   # 每个 stage ≥ 1 层
```

因为一级流水线的耗时由**最慢那张卡**决定，按吞吐量分配层数才能让各级耗时相等。

### 全组合搜索

枚举 `pp ∈ divisors(N)`、`tp ∈ divisors(N ∕ pp)`、`dp = N ∕ (tp × pp)`，
对每个组合跑一次评估，过滤 OOM 后按 `total_ms` 升序返回。

---

## 局限与免责

- 所有延迟/显存数字是**解析代价模型估算**，未做真实 NCCL / CUDA 实测；
- 设备 TFLOPS 取「有效密集算力」而非峰值，带宽取互连带宽，均为近似值；
- TP 正确性在 **CPU/numpy** 上验证（同一套 Megatron 切分逻辑），不代表真实多卡通信开销；
- 未覆盖：量化（INT8/FP8）、ZeRO/offload、序列并行、专家并行——这些是后续可扩展方向。

**结论：它适合用来理解「切分值不值得、该选 tp 还是 pp、异构卡怎么分层」，不适合直接用来估算线上吞吐。**

---

## License

MIT
