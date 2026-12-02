# 大模型切分的「相变」：上下文一长，最优并行策略为什么会翻转？

> 关键词：大模型切分 / 张量并行 / 流水线并行 / 长上下文 / 代价模型 / 相变

## 先说一个被忽略的事实

几乎所有讲大模型并行的文章，都在回答同一个问题：

> 「我这 8 张卡，跑这个模型，该用 TP 还是 PP？」

然后给出一个**静态答案**，比如「70B 用 tp=8，175B 用 tp=8 pp=1」。

但真实的推理场景里，上下文长度是在变的：今天是 4k 的问答，明天是 32k 的文档总结，后天是 128k 的长文本。
**最优的切分方案会跟着变吗？**

会。而且不是渐变，是**相变**——在某个上下文长度附近，最优策略会突然从「流水线并行主导」翻到「张量并行主导」。

我写了一个可复现的小工具来把这件事算出来。先看结论：

| 模型 / 集群 | 最优切分翻转 | 发生区间 | 相变点注意力占比 |
|---|---|---|---|
| LLaMA-2-7B / 8×RTX4090 | `tp=2 pp=4` → `tp=4 pp=2` | 32k ~ 49k tokens | ~45% |
| LLaMA-2-13B / 8×RTX4090 | `tp=2 pp=4` → `tp=4 pp=2` | 16k ~ 24k tokens | ~25% |

同一批卡、同一个模型，**只是把上下文从 16k 拉到 24k，最优方案就变了**。

这篇文章讲清楚三件事：为什么会相变、怎么用代码把它算出来、以及这个结论对工程有什么用。

> 所有数字都能用仓库里一条 `python demo.py` 复现。这是**代价模型估算 + CPU 数值验证**，不是真实多卡 benchmark，文末会如实说明局限。

---

## 一、相变的物理根源：计算是平方，通信是线性

普通的「TP vs PP」讨论，隐含假设是：计算量随上下文**线性**增长。

但注意力的计算量不是线性的。

一层 Transformer 的前向 FLOPs 大致分两块：

```
线性部分（权重矩阵乘） = 2 × 每层参数量 × batch × seq_len        → O(seq)
注意力部分（QK^T + AV） = 2 × batch × seq_len² × hidden          → O(seq²)
```

而张量并行的通信量（ring all-reduce）是：

```
all-reduce 量 = 2 × (n − 1) / n × message
message       = batch × seq_len × hidden × dtype                 → O(seq)
```

**计算 O(seq²)，通信 O(seq)** —— 这个不对称，就是相变的根源。

- **短上下文**：线性项占绝对主导，计算和通信都近似随 seq 线性增长，两者的相对比例几乎不变。
  这时 PP 的气泡成本、TP 的通信成本都相对稳定，谁的固定开销小谁赢。
- **长上下文**：二次注意力项迅速膨胀，计算量爆炸式增长；而 TP 的通信量还只是线性。
  于是**把计算切开（TP）省下的时间，开始压倒它的通信成本**，最优策略翻转到 TP。

一句话：**上下文越长，计算越贵，越值得为了切计算而付出通信代价。**

---

## 二、先把显存和代价算清楚

在谈相变之前，得先有一个靠谱的代价模型。显存有**四本账**：

```
权重     = 每层参数量 × dtype 字节数 × 层数 / TP
KV Cache = 2 × kv_heads × head_dim × dtype × 层数 × batch × seq_len
激活     = batch × seq_len × hidden × dtype × buffer 系数
运行时   = CUDA context / 显存碎片（约 1.5 GB/卡）
```

以 LLaMA-2-70B（69.0B 参数，bf16，batch=1，seq=2048）为例：

| 项目 | 大小 |
|---|---|
| 权重 | 127.5 GB |
| KV Cache（2k 上下文） | 0.62 GB |
| 激活（4× buffer） | 0.12 GB |
| **合计** | **128.2 GB** |
| 单张 A100-80G 可用（90%） | 72.0 GB → **放不下** |

权重占 99.5%，所以切权的优先级永远最高。但注意：KV Cache 是随 `seq_len` **线性**增长的，
上下文拉到 128k 时它会变成不可忽视的一块——这也是「显存悬崖」的来源。

代价模型的代码（`cost_model.py`）：

```python
def kv_cache_bytes(spec, layers, batch, seq_len):
    per_token_per_layer = 2 * spec.kv_heads * spec.head_dim * spec.dtype_bytes
    return per_token_per_layer * layers * batch * seq_len

def attention_flops(spec, batch, seq_len):
    # QK^T + AV，因果 mask 折半后约 2 * batch * seq^2 * hidden
    return 2.0 * batch * seq_len * seq_len * spec.hidden
```

一级流水线的耗时（`planner.py`）把线性项和二次项都算进去：

```python
linear = 2.0 * spec.params_per_layer * tokens
attn   = attention_flops(spec, batch, seq_len)
flops  = (linear + attn) * layers / tp          # 计算随 tp 减小
compute_ms = flops / (slowest * 1e12) * 1000.0

vol    = tp_allreduce_bytes(spec, tp, batch, seq_len) * layers
comm_ms = vol / (bw * 1e9) * 1000.0             # 通信不随 tp 有效减小
```

**关键就在这两行**：`compute_ms` 里 `flops` 被 `tp` 除，而 `comm_ms` 的 `vol` 几乎与 `tp` 无关（只乘了个 `(tp-1)/tp` 的系数）。
于是 `tp` 越大，计算越省、通信几乎不变。当计算（尤其是二次项）足够大时，增大 `tp` 的净收益就转为正。

---

## 三、规划器：异构集群也能用

光有公式不够，还得有搜索。规划器做三件事：

**（1）LPT 分组**：异构卡按显存降序，依次放进负载最小的 stage，避免小显存卡先爆。

```python
def balance_stages(devices, pp):
    bins = [[] for _ in range(pp)]
    load = [0.0] * pp
    for dev in sorted(devices, key=lambda d: d.vram_gb, reverse=True):
        i = min(range(pp), key=lambda k: load[k])
        bins[i].append(dev)
        load[i] += dev.vram_gb
    return bins
```

**（2）按吞吐量比例分层**（消除木桶效应）：

```python
stage_throughput = len(stage) * min(d.tflops for d in stage)
layers = split_proportional(spec.layers, [每级吞吐量...])
```

因为一级流水线的耗时由**最慢那张卡**决定，层数必须按吞吐量分，而不是平均分。

**（3）枚举所有 `(tp, pp)`**，过滤 OOM 后按总延迟排序：

```python
def search(spec, devices, batch=1, seq_len=2048, micro_batches=8):
    n = len(devices)
    plans = []
    for pp in divisors(n):
        for tp in divisors(n // pp):
            plan = plan_hetero(spec, devices, tp, pp, batch, seq_len, micro_batches)
            plan.dp = n // (tp * pp)
            plans.append(plan)
    return sorted([p for p in plans if p.feasible], key=lambda p: p.total_ms)
```

---

## 四、把「相变」真正算出来

有了规划器，相变就变成一个很简单的循环：**固定集群，扫描上下文长度，看最优 `(tp, pp)` 什么时候变。**

```python
def sweep(spec, devices, seq_list, batch=1, micro_batches=8):
    points = []
    for seq in seq_list:
        plans = search(spec, devices, batch=batch, seq_len=seq,
                       micro_batches=micro_batches)
        points.append(PhasePoint(seq, plans[0] if plans else None))
    return points

def phase_shifts(points):
    shifts, prev = [], None
    for pt in points:
        if not pt.feasible:
            prev = None
            continue
        if prev is not None and pt.key != prev.key:
            shifts.append({"seq_before": prev.seq_len,
                           "seq_after": pt.seq_len,
                           "from": prev.key, "to": pt.key})
        prev = pt
    return shifts
```

再顺手用二分搜索求「显存悬崖」——这个集群最多能撑多长上下文：

```python
def max_context(spec, devices, batch=1, micro_batches=8, lo=256, hi=1 << 21):
    # 显存随 seq 单调增长 → 可行性单调，可二分
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if search(spec, devices, batch, mid, micro_batches):
            lo = mid
        else:
            hi = mid - 1
    return lo
```

---

## 五、实验数据

> `batch=1, micro_batches=8`，显存利用率上限 90%，代价模型估算。

### 5.1 相变：LLaMA-2-7B / 8×RTX4090-24G

| seq_len | 最优 `(tp, pp)` | 注意力占比 | 总延迟 |
|---|---|---|---|
| 4096 | (2, 4) | 7.7% | 571 ms |
| 8192 | (2, 4) | 14.2% | 1215 ms |
| 16384 | (2, 4) | 24.9% | 2724 ms |
| 24576 | (2, 4) | 33.2% | 4526 ms |
| 32768 | (2, 4) | 39.9% | 6621 ms |
| **49152** | **(4, 2)** | 49.9% | 11377 ms |
| 65536 | (4, 2) | 57.0% | 17088 ms |

### 5.2 相变：LLaMA-2-13B / 8×RTX4090-24G

| seq_len | 最优 `(tp, pp)` | 注意力占比 | 总延迟 |
|---|---|---|---|
| 4096 | (2, 4) | 6.2% | 1068 ms |
| 8192 | (2, 4) | 11.7% | 2250 ms |
| 16384 | (2, 4) | 20.9% | 4958 ms |
| **24576** | **(4, 2)** | 28.4% | 8062 ms |
| 32768 | (4, 2) | 34.6% | 11499 ms |
| 49152 | (4, 2) | 44.2% | 19498 ms |
| 65536 | (4, 2) | 51.4% | 28996 ms |

模型越大，相变点越靠前（7B 在 40k 左右，13B 在 20k 左右）——因为大模型的线性项更重，
需要更长的上下文才能让二次项追上，但相对而言 13B 的单位层参数更多，翻转得更早。

### 5.3 显存悬崖

| 集群 | 最大可支撑上下文 |
|---|---|
| 70B / 8×RTX4090-24G | ≈ 90,931 tokens |
| 70B / 8×A100-80G | ≈ 1,191,936 tokens |
| 70B / 4×A100+4×A6000 | ≈ 562,790 tokens |

这张表非常实用：**消费级 4090 跑 70B，上下文天花板大约 90k**；换成 A100 直接到百万级。

---

## 六、附带发现：异构集群里 TP 会被「带宽劝退」

在 2k 上下文下，同一个规划器还给出一个反直觉结果。**4×A100-80G + 4×A6000-48G 跑 GPT-3-175B：**

| 方案 | 总延迟 |
|---|---|
| **tp=1 pp=8** | **6224.9 ms** ← 最优 |
| tp=4 pp=2 | 9983.1 ms |
| tp=8 pp=1 | 10081.8 ms |
| tp=2 pp=4 | 11371.1 ms |

规划器**主动避开了所有 TP 方案**。原因：A6000 只有 32 GB/s 的 PCIe 带宽（A100 是 600 GB/s NVLink），
一旦跨卡 TP，all-reduce 直接压垮计算收益。**异构集群先看带宽，再看算力。**

而如果只用「平均分层 + 连续分组」跑同样的 8 卡：

| 策略 | 每级层数 | 总延迟 |
|---|---|---|
| 均匀分层 | [12]×8 | 14939.8 ms |
| **异构感知（本项目）** | [19,19,19,19, 5,5,5,5] | **6224.9 ms** |

**2.40× 加速**，纯粹来自把已有的卡用明白。

---

## 七、TP 到底无损吗？numpy 亲手验证

张量并行切开再拼回来，数值会变吗？不会。用 numpy 复现 Megatron 的**列并行 + 行并行**：

SwiGLU MLP 是 `h = silu(x@W1) * (x@W3)`，`y = h@W2`。
`W1/W3` 按输出维切（列并行，激活前无需通信），`W2` 按输入维切（行并行，最后一次 all-reduce 求和）。

实测（float32，tokens=64，hidden=512，ffn=1376）：

| tp | max_abs_err | 相对误差 | 权重/卡(MB) | all-reduce/卡(KB) |
|---|---|---|---|---|
| 1 | 0.000e+00 | 0.000e+00 | 8.06 | 0.0 |
| 2 | 1.937e-07 | 5.137e-07 | 4.03 | 64.0 |
| 4 | 1.937e-07 | 5.137e-07 | 2.02 | 192.0 |
| 8 | 2.086e-07 | 5.532e-07 | 1.01 | 448.0 |

`tp=8` 时每卡权重降到 1/8，误差始终在 float32 舍入量级（~2e-7）。
**让 TP 变慢的是通信，不是精度**——这也正好呼应前面「计算 vs 通信」的相变逻辑。

---

## 八、工程落地要点

1. **别把切分当静态决策**。服务长上下文模型时，按实际 `seq_len` 重新规划一次，可能省下可观的延迟。
2. **先算显存四本账，再谈并行**。权重是大头，但长上下文下 KV Cache 会追上来。
3. **异构集群先看带宽再看算力**。有慢速 PCIe 卡参与 TP，all-reduce 会成为瓶颈，宁可选多 stage PP。
4. **层数按吞吐量分，不要平均分**。`stage 吞吐量 = k × min(TFLOPS)`。
5. **长上下文时 TP 更划算**。二次注意力让计算变贵，切计算的收益超过通信成本。
6. **显存留 10% 余量**。CUDA context、碎片、通信 buffer 都会偷内存。

---

## 九、诚实地说明局限

- 所有延迟/显存数字是**解析代价模型估算**，没做真实 NCCL / CUDA 多卡实测；
- 注意力按 FlashAttention 假设不物化 `seq²` 矩阵，但**计算量**仍计入 `O(seq²)`；
- 设备 TFLOPS 取有效密集算力而非峰值，带宽取互连带宽，均为近似；
- 未覆盖量化（INT8/FP8）、ZeRO/offload、序列并行、专家并行。

**它适合回答「该选 tp 还是 pp、异构卡怎么分层、能撑多长上下文」，不适合直接估算线上吞吐。**

---

## 十、代码仓库

完整代码（含相变图谱、单元测试、一键 demo）：

> GitHub：`https://github.com/evan66667/llm-slicer`

```bash
pip install numpy
python demo.py                              # 复现本文所有数据
python -m unittest discover -s tests -v     # 10 个单元测试
```

```
llm_slicer/cost_model.py       # 显存 / 计算 / 通信代价公式
llm_slicer/planner.py          # 异构感知切分规划器
llm_slicer/phase.py            # 切分相变图谱 + 显存悬崖二分
llm_slicer/tensor_parallel.py  # numpy 验证 TP 数值无损
demo.py                        # 一键复现
```

---

**一句话总结**：大模型切分不是一道静态算术题，而是一张随上下文演化的相变图谱——
计算按平方涨、通信按线性涨，当上下文足够长，最优策略就会从流水线并行翻向张量并行。
