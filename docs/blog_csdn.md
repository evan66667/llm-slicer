# 手写一个大模型切分规划器：为什么异构显卡混插时「平均分层」是最差的选择？

> 关键词：大模型切分 / 张量并行 / 流水线并行 / 异构 GPU / 代价模型 / Megatron

## 一、从一个真实痛点说起

市面上的大模型并行教程，几乎都是这么教的：

1. 数据并行（DP）：每张卡一份完整模型，喂不同数据；
2. 张量并行（TP）：把一层权重切开，卡之间 all-reduce；
3. 流水线并行（PP）：把层按顺序切成若干段，每张卡跑一段。

然后给一句「用 `layers // pp` 平均分层就行」。

问题在于，**真实实验室和公司里的机器往往是拼起来的**：4 块 A100-80G，再插 4 块 A6000-48G，
甚至混入几块 RTX 4090。这时候如果你还老老实实把 96 层平均分成 8 段、每段 12 层，
会发生什么？

- A100 那 4 段跑得飞快，A6000 那 4 段慢 4 倍；
- 流水线每一拍都要等最慢的那一段；
- 于是 4 块 A100 大部分时间在**空转等 A6000**。

本文要做的，就是把「每段分多少层」从拍脑袋变成**可计算、可验证的工程决策**。
最后你会看到一个漂亮的数字：同样的 8 块卡，只改分层策略，端到端快 **2.40 倍**。

> 项目完全零依赖（Python + numpy），所有结论都能一条命令复现：
> `python demo.py`

---

## 二、先算清楚：显存到底被谁吃了

在谈切分之前，必须先回答「一个模型到底要多少显存」。很多人卡在 OOM，就是因为只算了权重。
实际上显存有**四本账**：

```
权重     = 每层参数量 × dtype 字节数 × 层数 / TP
KV Cache = 2 × kv_heads × head_dim × dtype × 层数 × batch × seq_len
激活     = batch × seq_len × hidden × dtype × buffer 系数
运行时   = CUDA context / 显存碎片（约 1.5 GB/卡）
```

以 LLaMA-2-70B（69.0B 参数，bf16，batch=1，seq=2048）为例，程序输出：

| 项目 | 大小 |
|------|------|
| 权重 | 127.5 GB |
| KV Cache（2k 上下文） | 0.62 GB |
| 激活（4× buffer） | 0.12 GB |
| **合计** | **128.2 GB** |
| 单张 A100-80G 可用（90%） | 72.0 GB → **放不下** |

注意两个反直觉的点：

1. **权重是绝对大头**（127.5/128.2 ≈ 99.5%）。所以「省显存」的第一优先级永远是切权重。
2. **KV Cache 在短上下文下几乎可以忽略**。但它是随 `seq_len` 线性增长的——论文里 32k、128k 上下文才是真正的显存杀手。本文固定 2k 上下文，故 KV 只占 0.62 GB。

代码里这部分很直白：

```python
@dataclass(frozen=True)
class ModelSpec:
    name: str
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    intermediate: int
    vocab: int = 32000
    dtype_bytes: int = 2  # bf16

    @property
    def head_dim(self):        return self.hidden // self.heads
    @property
    def attn_params(self):
        kv_dim = self.kv_heads * self.head_dim
        return 2 * self.hidden * self.hidden + 2 * self.hidden * kv_dim
    @property
    def mlp_params(self):
        return 3 * self.hidden * self.intermediate  # SwiGLU: gate/up/down
```

把 `params_per_layer × dtype_bytes` 一乘，就是每层权重字节数，再乘层数、除以 TP，就是每卡权重。

---

## 三、TP 和 PP：两条完全不同的取舍曲线

切分方案的核心矛盾，其实就两句话：

- **TP 省显存，但通信贵**。TP 越大，每卡权重越小，但跨卡 all-reduce 量上升。
- **PP 省显存，但有气泡**。PP 越大，每卡层数越少，但流水线填充/排空有气泡。

### TP 的通信代价（Ring all-reduce）

```
all-reduce 量 = 2 × (n − 1) / n × message
message       = batch × seq_len × hidden × dtype
```

这个公式里有个细节值得说：`2(n−1)/n` 当 `n → ∞` 时趋近于 2，也就是说**再怎么加卡，
单次 all-reduce 的通信量下界就是 message 的 2 倍**。TP 不是免费的午餐。

### PP 的气泡

```
makespan = (micro_batches + pp − 1) × 最慢一级的耗时
气泡率   = (pp − 1) / (micro_batches + pp − 1)
```

micro-batch 越多，气泡占比越小。本文固定 8 个 micro-batch——这是工程上常见的选择：
再大能让气泡更小，但会推高激活显存。

### 关键洞察：混合带宽会「杀死」TP

我们看一个真实的对比。同样是 8 卡跑 LLaMA-2-70B：

**同构 8×A100-80G**（NVLink 600 GB/s）：

| 方案 | 总延迟 |
|------|--------|
| **tp=8 pp=1** | **961.3 ms** ← 最优 |
| tp=4 pp=2 | 1041.2 ms |
| tp=2 pp=4 | 1247.9 ms |
| tp=1 pp=8 | 1684.9 ms |

同构 + 高带宽，TP 越大越好，因为 all-reduce 便宜。

**混插 4×A100-80G + 4×A6000-48G 跑 GPT-3-175B**（A6000 只有 32 GB/s PCIe）：

| 方案 | 总延迟 |
|------|--------|
| **tp=1 pp=8** | **6124.5 ms** ← 最优 |
| tp=4 pp=2 | 9838.5 ms |
| tp=8 pp=1 | 9953.3 ms |
| tp=2 pp=4 | 11194.4 ms |

看到没？规划器**主动避开了所有 TP 方案**，选了 `tp=1 pp=8`。
原因很简单：A6000 的 PCIe 带宽只有 A100 的 1/19，一旦跨卡 TP，通信开销直接压垮计算收益。

**这就是异构集群和同构集群在策略上的根本分歧：同构看算力，异构先看带宽。**

---

## 四、本文的核心创新：按吞吐量比例分配层数

前面说的「平均分层」为什么差？因为流水线一级的耗时由**最慢那张卡**决定。

假设一个 stage 里有 `k` 张卡，做 TP，那么这个 stage 的有效吞吐量是：

```
stage 吞吐量 = k × min(TFLOPS)     ← 注意是 min，不是平均！
```

A100 是 312 TFLOPS，A6000 是 77 TFLOPS。一个 4 卡 A100 stage 吞吐量是 `4×312=1248`；
一个 4 卡 A6000 stage 是 `4×77=308`。差了 4 倍。

所以如果平均分层，A6000 那个 stage 的耗时会远远超过 A100 的 stage，
整条流水线被它拖死。

**正确做法：按每级吞吐量成比例地分配层数。**

```
每级层数 = split_proportional(总层数, [吞吐量_1, 吞吐量_2, ...])
```

### 两个配套算法

**（1）LPT 分组：按显存把异构卡装进 stage**

先把异构卡按显存**降序**排序，依次放进当前负载最小的 stage：

```python
def balance_stages(devices, pp):
    bins = [[] for _ in range(pp)]
    load = [0.0] * pp
    for dev in sorted(devices, key=lambda d: d.vram_gb, reverse=True):
        i = min(range(pp), key=lambda k: load[k])   # 负载最小的 stage
        bins[i].append(dev)
        load[i] += dev.vram_gb
    return bins
```

这是经典的 LPT（Longest Processing Time）贪心装箱，保证每个 stage 的总显存尽量接近，
避免 48G 的小卡被塞进 12 层的 stage 直接 OOM。

**（2）比例分层：把层数按整数比例分下去**

```python
def split_proportional(total, weights):
    s = sum(weights)
    raw = [total * w / s for w in weights]
    out = [max(1, int(math.floor(r))) for r in raw]   # 每级至少 1 层
    while sum(out) > total:                            # 多了就削最大的
        i = out.index(max(out))
        out[i] -= 1
    while sum(out) < total:                            # 少了补给欠账最多的
        i = max(range(len(out)), key=lambda k: raw[k] - out[k])
        out[i] += 1
    return out
```

两步 `while` 负责把「浮点比例」校正成「整数且总和恰好等于总层数」，同时保证每级 ≥ 1 层。

### 全组合搜索

最后，枚举所有合法的 `(tp, pp, dp)`：

```python
def search(spec, devices, batch=1, seq_len=2048, micro_batches=8):
    n = len(devices)
    plans = []
    for pp in divisors(n):
        for tp in divisors(n // pp):
            dp = n // (tp * pp)
            plan = plan_hetero(spec, devices, tp, pp, batch, seq_len, micro_batches)
            plan.dp = dp
            plans.append(plan)
    feasible = [p for p in plans if p.feasible]
    feasible.sort(key=lambda p: p.total_ms)
    return feasible
```

过滤掉 OOM 的方案后，按流水线总延迟升序返回。最优方案就是这个集群的「切分签」。

---

## 五、效果：同一个集群，2.40 倍差距

这是全文最有说服力的实验。**GPT-3-175B，4×A100-80G + 4×A6000-48G，固定 tp=1 pp=8**，
只改变分层策略：

| 策略 | 每级层数 | 每级耗时 | 总延迟 |
|------|----------|----------|--------|
| 均匀分层 + 连续分组 | [12]×8 | [241.8×4, 979.9×4] ms | 14698.8 ms |
| **异构感知（本项目）** | [19,19,19,19, 5,5,5,5] | 相对均衡 | **6124.5 ms** |

**加速比 2.40×。**

注意均匀分层下每级耗时 `[241.8×4, 979.9×4]` —— 前 4 级（A100）只用 241.8ms，
后 4 级（A6000）要 979.9ms。每拍都要等 979.9ms，前 4 级干完 241.8ms 就开始空转，
**约 75% 的时间在浪费**。

而按吞吐量比例分成 `[19,19,19,19,5,5,5,5]` 后，A100 多扛一些层、A6000 少扛一些层，
每级耗时被拉平，流水线不再有木桶短板。

这 2.40× 不是靠堆硬件，纯粹是靠**把已有的卡用明白**。

---

## 六、TP 到底是不是无损的？用 numpy 亲手验证

盘完规划器，必须回答一个问题：**张量并行切开再拼回来，数值会不会变？**

答案是不会（在浮点误差范围内）。但比起背结论，我更想带你用 numpy 复现 Megatron 的
**列并行 + 行并行**，亲眼看误差。

### SwiGLU MLP 的结构

LLaMA / PaLM 这类模型的前馈层是：

```
h = silu(x @ W1) * (x @ W3)
y = h @ W2
```

Megatron 的切法是：

- **列并行**：`W1`、`W3` 按**输出维**切。因为 `silu` 和逐元素乘都是 elementwise，
  所以切完直接算，**激活前不需要任何通信**；
- **行并行**：`W2` 按**输入维**切。每个 rank 算出一个部分和，最后**一次 all-reduce 求和**。

实现只有几十行：

```python
def tp_mlp(x, w1, w3, w2, tp):
    w1_parts = np.split(w1, tp, axis=1)   # 列并行
    w3_parts = np.split(w3, tp, axis=1)
    w2_parts = np.split(w2, tp, axis=0)   # 行并行

    partials = []
    for i in range(tp):
        hi = silu(x @ w1_parts[i]) * (x @ w3_parts[i])
        partials.append(hi @ w2_parts[i])

    y = partials[0]
    for p in partials[1:]:
        y = y + p                          # 模拟 all-reduce(sum)
    return y
```

### 实测误差表

`tokens=64, hidden=512, ffn=1376`，float32：

| tp | max_abs_err | 相对误差 | 权重/卡(MB) | all-gather/卡(KB) | all-reduce/卡(KB) |
|----|-------------|----------|-------------|-------------------|-------------------|
| 1 | 0.000e+00 | 0.000e+00 | 8.06 | 172.0 | 0.0 |
| 2 | 1.937e-07 | 5.137e-07 | 4.03 | 172.0 | 64.0 |
| 4 | 1.937e-07 | 5.137e-07 | 2.02 | 172.0 | 192.0 |
| 8 | 2.086e-07 | 5.532e-07 | 1.01 | 172.0 | 448.0 |

结论非常清晰：

1. `tp=8` 时每卡权重降到 **1/8**（8.06 → 1.01 MB）；
2. 误差始终在 **~2e-7**，就是 float32 的舍入量级，**没有任何精度损失**；
3. all-reduce 量随 tp 增长（0 → 64 → 192 → 448 KB）——这正是前面说的「TP 不是免费」的量化体现。

所以「张量并行会造成精度下降」是个常见误解。真正让 TP 变慢的是**通信**，不是精度。

---

## 七、工程落地要点

如果你要把这套思路用到真实训练/推理里，几个踩过坑的建议：

1. **先算显存再谈并行**。很多人一上来就 `tp=8`，结果 KV Cache 和激活把卡塞爆。先把四本账列出来。
2. **异构集群先看带宽，再看算力**。只要有一张慢速 PCIe 卡参与 TP，all-reduce 就会成为瓶颈，
   此时宁可选 `tp=1` 的多 stage PP。
3. **层数不平均分配**。按 `stage 吞吐量 = k × min(TFLOPS)` 成比例分，能直接吃掉木桶效应。
4. **micro-batch 数量要够**。8 个以上能把 PP 气泡压到可接受范围（`(pp−1)/(m+pp−1)`）。
5. **显存留 10% 余量**。CUDA context、显存碎片、通信 buffer 都会偷偷吃内存，`0.9×` 是工程经验值。

---

## 八、诚实地说明局限

为了避免误导，必须讲清楚这个项目**没做什么**：

- 所有延迟/显存数字是**解析代价模型估算**，没有做真实 NCCL / CUDA 多卡实测；
- 设备 TFLOPS 用的是「有效密集算力」而非厂商峰值，带宽是互连带宽，都是近似值；
- TP 正确性是在 **CPU/numpy** 上验证的（同一套 Megatron 切分逻辑），不代表真实多卡通信开销；
- 未覆盖量化（INT8/FP8）、ZeRO/offload、序列并行、专家并行——这些是后续可扩展的方向。

**所以它适合回答「切分值不值得、该选 tp 还是 pp、异构卡怎么分层」，不适合直接拿来估算线上吞吐。**

---

## 九、代码仓库

完整代码（含单元测试、一键 demo）已开源：

> GitHub：`https://github.com/evan66667/llm-slicer`

```bash
pip install numpy
python demo.py                    # 跑出本文所有实验数据
python -m unittest discover -s tests -v   # 7 个单元测试全绿
```

项目结构：

```
llm_slicer/cost_model.py       # 显存与通信代价公式
llm_slicer/planner.py          # 异构感知切分规划器
llm_slicer/tensor_parallel.py  # numpy 验证 TP 数值无损
tests/test_slicer.py           # 单元测试
demo.py                        # 一键复现实验
```

如果这篇文章帮你理清了 TP/PP 的取舍，欢迎点个 Star。

---

**一句话总结**：大模型切分不是「平均分」，而是「按吞吐量分」；
异构集群里，先看带宽再谈算力，把已有的卡用明白，比堆卡更值钱。
