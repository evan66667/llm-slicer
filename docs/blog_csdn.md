# 大模型该怎么"拆"：从集群的相变点，到 Android 端侧的预算 App

> 这学期我花时间最多的是模型部署这一块，所以这篇写它。一开始是纯 Python、跑在电脑上的工具，讲大模型怎么"拆"到多张卡上；后来我把同一套内存账移植成了一个 Android App（第 8 节），在模拟器上跑通并截了图，所以它同时也是这次移动开发方向的实践。
>
> 全文的数字都是我自己跑出来的：集群部分是 `demo.py` 的输出，端侧部分是模拟器里 App 的真实截图，复现方式在文末。

---

## 1. 起因：一张卡装不下模型

大模型的参数存在显存里，bf16 精度下一个参数占 2 字节。以 LLaMA-2-70B 为例，光是权重就 690 亿 × 2 ≈ 128 GB，一张 A100 只有 80 GB（实际还要留余量），根本装不下。

所以要"拆"，也就是模型并行。拆法主要有两种，我用大白话理解：

**竖着切（PP，流水线并行）**：模型有 80 层，前 10 层放卡 1，再 10 层放卡 2……像流水线工人接力。好处是每张卡只需要存自己那 10 层的权重；坏处是有"等上一道工序"的空转，而且一旦某个工人慢，所有人都得等他。

**横着切（TP，张量并行）**：每一层都切成 8 份，8 张卡一起算同一层，算完把结果拼起来。好处是每层的计算被分摊了；坏处是每算完一层就要互相"对答案"，这个通信是要花时间的。

网上的教程一般给出一个固定答案，比如"70B 就是 tp=8 pp=1"。但我自己动手算的时候发现，这个答案其实有个没写出来的前提：**上下文长度是固定的**。而我实际用的时候，今天是几百字的问答，明天是几万字的文档总结，这个长度一直在变。

所以我想做一个工具，回答两个问题：

1. 给定模型和一堆（可能型号不一样的）卡，最优的 `(tp, pp)` 是多少？
2. 上下文变长以后，这个最优解会不会变？在哪变？

---

## 2. 第一步：先把显存算清楚

在谈怎么拆之前，得先能算"装不装得下"。我把显存分成四笔账（代码在 `llm_slicer/cost_model.py`）：

```
权重     = 每层参数量 × dtype 字节数 × 层数 / TP
KV Cache = 2 × kv_heads × head_dim × dtype × 层数 × batch × seq_len
激活     = batch × seq_len × hidden × dtype × buffer 系数（我取 4）
运行时   = CUDA context、显存碎片等固定开销（我按 1.5 GB/卡算）
```

四项加起来不超过单卡显存的 90%，我就认为这个方案可行，否则算 OOM。

跑 LLaMA-2-70B（80 层、hidden 8192、bf16、batch=1、2k 上下文），`python demo.py` 的输出是这样的：

```
模型: LLaMA-2-70B  层数=80 hidden=8192 参数=69.0B
  权重 (bf16)        :    127.5 GB
  KV Cache (2k ctx)  :     0.62 GB
  激活 (4x buffers)  :     0.12 GB
  合计               :    128.2 GB
  单张 A100-80G 可用 :     72.0 GB  -> 放不下
```

两个收获：

1. 权重占了 99% 以上，所以量化和切分的收益基本都来自这一项；
2. 但 KV Cache 是跟着上下文长度**线性**涨的。2k 时才 0.62 GB，到 128k 就是 40 GB 左右——也就是说，上下文越长，"装不下"的原因会慢慢从权重大变成 KV Cache 大。

这里我踩过一个坑，值得记一下：KV Cache 应该按 **kv_heads** 算，不是 heads。70B 用了 GQA，只有 8 个 kv head，每 token 每层是 `2 × 8 × 128 × 2 = 4 KB`。我一开始按 heads=64 算，KV Cache 直接大了 8 倍，结果本来能跑的方案全被我判成了 OOM。后来看 LLaMA-2 的论文才反应过来，改完以后结论才正常。

---

## 3. 第二步：写个搜索器，把所有拆法都算一遍

有了公式还需要搜索，因为 `(tp, pp)` 的组合并不多，暴力枚举完全够用。我的搜索器做三件事（`llm_slicer/planner.py`）。

**第一件，把卡分到各个 stage。** 如果卡不一样（比如 4 张 A100 + 4 张 A6000），按显存从大到小排，依次放进当前最"空"的那一级：

```python
def balance_stages(devices, pp):
    bins, load = [[] for _ in range(pp)], [0.0] * pp
    for dev in sorted(devices, key=lambda d: d.vram_gb, reverse=True):
        i = min(range(pp), key=lambda k: load[k])
        bins[i].append(dev); load[i] += dev.vram_gb
    return bins
```

这就是算法课上学过的贪心装箱（LPT），目的是别让小显存的卡先爆掉。

**第二件，决定每级分几层。** 这一步我一开始写错了。我原本想当然地按 `层数 // pp` 平均分，结果发现混插集群的数字特别难看：A6000 那一级要跑 996 ms，A100 那一级 245 ms 就跑完了在那干等，等于 4 张 A100 白闲着。

问题在于，一级流水线的耗时是由**这一级最慢的卡**决定的，所以层数要按这一级的"吞吐能力"来分，而不是平均分：

```python
def _stage_throughput(stage):
    return len(stage) * min(d.tflops for d in stage)
```

A100 是 312 TFLOPS、A6000 是 77 TFLOPS，算下来大概是 4:1 的关系，所以层数该分成 19:5 左右，而不是 12:12。改完之后，八级耗时基本拉平（389 ms 和 415 ms），总时间从 14939.8 ms 降到 6224.9 ms，**2.40 倍**。

![均匀分层 vs 按吞吐比例分层的单级耗时](assets/fig_stage.png)

*图 1：同样 8 张卡（4×A100 + 4×A6000），只把层数从 `[12]×8` 改成 `[19,19,19,19,5,5,5,5]`，后面 4 级就从 996 ms 压到 415 ms。*

终端里跑出来的输出（内容先原样存成文本，再按节渲染成图，做法在第 11 节说明）：

![异构感知 vs 均匀切分的运行输出](assets/run_demo_3.png)

*图 2：`demo.py` 第 3 节的输出，加速比 2.40×。*

**第三件，把所有 `(tp, pp)` 组合都试一遍**，把显存不够的丢掉，剩下的按总时间排序。流水线的总时间我按 1F1B 调度的公式估：`(micro_batches + pp − 1) × 最慢一级的耗时`。

跑出来的结果，跟我的直觉能对上：同构 8×A100 跑 70B 时，通信便宜，所以 `tp=8 pp=1` 最快。

| 方案 | 总延迟 |
|---|---|
| **tp=8 pp=1** | **978.9 ms** |
| tp=4 pp=2 | 1061.0 ms |
| tp=2 pp=4 | 1272.2 ms |
| tp=1 pp=8 | 1718.0 ms |

---

## 4. 第三步：一个我没预料到的现象

工具写完以后，我想让它支持不同的上下文长度（毕竟实际用的时候长度会变），就加了个参数，然后顺手扫了一遍：4k、8k、16k……看最优方案会不会变。

结果它真的变了。

LLaMA-2-7B、8 张 RTX4090 的情况下：

| 上下文长度 | 最优方案 | 注意力计算占比 | 总延迟 |
|---|---|---|---|
| 4096 | tp=2 pp=4 | 7.7% | 571 ms |
| 8192 | tp=2 pp=4 | 14.2% | 1215 ms |
| 16384 | tp=2 pp=4 | 24.9% | 2724 ms |
| 24576 | tp=2 pp=4 | 33.2% | 4526 ms |
| 32768 | tp=2 pp=4 | 39.9% | 6621 ms |
| **49152** | **tp=4 pp=2** | 49.9% | 11377 ms |
| 65536 | tp=4 pp=2 | 57.0% | 17088 ms |

LLaMA-2-13B 同样 8 张 4090，翻转得更早：

| 上下文长度 | 最优方案 | 注意力计算占比 | 总延迟 |
|---|---|---|---|
| 4096 | tp=2 pp=4 | 6.2% | 1068 ms |
| 8192 | tp=2 pp=4 | 11.7% | 2250 ms |
| 16384 | tp=2 pp=4 | 20.9% | 4958 ms |
| **24576** | **tp=4 pp=2** | 28.4% | 8062 ms |
| 32768 | tp=4 pp=2 | 34.6% | 11499 ms |
| 49152 | tp=4 pp=2 | 44.2% | 19498 ms |
| 65536 | tp=4 pp=2 | 51.4% | 28996 ms |

同一个模型、同一批卡，只是把上下文拉长，最优方案就从"竖着切"换成了"横着切"。

![相变图谱：7B 与 13B 在 8×RTX4090 上的最优方案随上下文变化](assets/fig_phase.png)

*图 3：横轴是上下文长度（对数），纵轴是总延迟（对数），点的颜色表示那个长度下的最优方案。两条竖虚线是后面第 5 节算出来的翻转点。*

下面是终端里的原始扫描结果：

![相变扫描的终端输出](assets/run_demo_5.png)

*图 4：`demo.py` 第 5 节的输出，包括 7B/13B 的逐长度最优方案和显存悬崖。*

我一开始没想明白为什么。后来把公式拆开看就清楚了：一层 Transformer 的计算量有两块，

```
线性部分（权重矩阵乘）：2 × 每层参数量 × batch × seq_len   → 跟长度成正比
注意力部分（QK^T、AV）：2 × batch × seq_len² × hidden       → 跟长度的平方成正比
```

而横着切（TP）要付的通信费只是：

```
all-reduce 量 = 2 × (n−1)/n × message，  message 跟 seq_len 成正比
```

**计算是平方涨，通信是线性涨。** 上下文短的时候，线性那部分占绝大多数，横切的通信费不划算；上下文一长，注意力那块的平方项迅速膨胀，把计算切开的收益就超过通信成本了。

对应到代码里就是这两行，也能看出来为什么 `tp` 越大越赚：

```python
linear = 2.0 * spec.params_per_layer * tokens
attn = attention_flops(spec, batch, seq_len)        # 2 * batch * seq^2 * hidden
flops = (linear + attn) * layers / tp               # 计算量被 tp 均分
compute_ms = flops / (slowest * 1e12) * 1000.0

vol = tp_allreduce_bytes(spec, tp, batch, seq_len) * layers
comm_ms = vol / (bw * 1e9) * 1000.0                 # 通信量只乘了 (tp-1)/tp
```

计算量除以 `tp`，通信量几乎不变，所以只要计算够大，增大 `tp` 就一定能赚回来。

---

## 5. 试着把"什么时候翻"算成一个公式

上面只是测出来"在 32k 和 49k 之间翻了"，但具体在哪，以及能不能直接算出来，我还挺好奇的。

这一步我是在 AI 助手辅助下推的公式，但每一步都在程序里验证过，所以后面给了对比表。

思路是只比较 `(tp=2, pp=4)` 和 `(tp=4, pp=2)` 这两个方案（在同构 8 卡上，这就是实际在竞争的两个）。记 `m` 为 micro-batches、`L` 是层数、`p` 是每层参数量、`h` 是 hidden、`tf` 是单卡算力、`bw` 是带宽。

**（1）两种方案的每级计算时间其实是一样的。** 因为每张卡承担的层数是 `L/(pp·tp) = L/8`，两种方案除下来相等：

```
c = (2p·seq + 2·seq²·h) · L/8 / (tf · 1e12)
```

**（2）通信时间差 3 倍。** 把 ring all-reduce 的体量套进去：

```
tp=2, pp=4：(tp−1)/tp = 0.5，每级 4 组层  → 1 × (2·seq·h) × L/4 = 0.5·seq·h·L
tp=4, pp=2：(tp−1)/tp = 0.75，每级 2 组层 → 1.5 × (2·seq·h) × L/2 = 1.5·seq·h·L
```

**（3）比总时间。** `(4,2)` 这一方案要乘的流水线系数是 `m+1`，`(2,4)` 是 `m+3`，所以 `(4,2)` 更快的条件是：

```
(m + 1) · (c + 3A) < (m + 3) · (c + A)          A 是 tp=2 时每级的通信时间
化简得：c > m · A
```

这个不等式本身挺有用的：**每级的计算时间要超过 m 倍的每级通信时间，翻转才划算。** 也就是说 micro-batches 开得越多，越能扛得住通信开销。

把 `c`、`A` 的表达式代进去，约掉 `L` 和 `seq`，就能解出翻转点：

```
seq* ≈ m · N · tf · 1000 / (4 · bw) − p_layer / hidden
```

代入我的参数（`m=8`、`N=8` 张卡、`tf=165`、`bw=32`），前面那个常数项正好是 82,500：

```
seq* ≈ 82,500 − p_layer / hidden
```

**验证的方法**：写个二分，在真正的规划器上找"最优方案第一次不再是 `tp=2 pp=4`"的那个长度。

```python
def flip_seq(spec, devs, lo=512, hi=1 << 18):
    while lo < hi:
        mid = (lo + hi) // 2
        p = search(spec, devs, 1, mid)[0]
        if (p.tp, p.pp) == (2, 4):
            lo = mid + 1
        else:
            hi = mid
    return lo
```

| 模型 | `p_layer / hidden` | 公式算出 | 程序实测 | 差值 |
|---|---|---|---|---|
| LLaMA-2-7B | 49,408 | 33,092 | **33,092** | < 1 token |
| LLaMA-2-13B | 61,952 | 20,548 | **20,548** | < 1 token |

对上了。这样就不用每次都扫一遍上下文长度，只要知道"每层参数量 ÷ hidden"这一个比值，就能直接算出这台机器上会从多长开始翻转。

顺带还解释了我一开始想不通的一件事：13B 在注意力占比只有 25% 的时候就翻了，7B 要等到 40%。我原先的直觉是"模型越大，线性项越重，应该越晚翻"，但数据显示 13B 反而更早。按公式看，真正起作用的是 `p/h` 这个比值——它越大，`82,500 − p/h` 越小，翻转越早。而 `p/h` 恰好就是"注意力计算量追平线性计算量"的那个长度，13B 的交叉点更靠前，所以它翻得早。直觉里漏掉的就是这一点：模型变大时线性项确实更重，但它的交叉点也前移了，两个效应是反向的。

再说一个副产品：翻转时的注意力占比其实也能算，是 `seq*/(seq* + p/h)`，代入后 7B 约 40.1%、13B 约 24.9%，和上面表格里夹住翻转点的两个采样点（39.9%/49.9%、20.9%/28.4%）对得上。所以"翻在注意力占比多少"不是个经验值，是被 `p/h` 决定的。

---

## 6. 一个和直觉相反的发现：带宽比算力更要紧

前面都在说同构卡。我还试了混插的情况：4 张 A100-80G + 4 张 A6000-48G，跑一个 96 层、hidden 12288 的模型（GPT-3 规模），2k 上下文。

| 方案 | 总延迟 |
|---|---|
| **tp=1 pp=8** | **6224.9 ms** |
| tp=4 pp=2 | 9983.1 ms |
| tp=8 pp=1 | 10081.8 ms |
| tp=2 pp=4 | 11371.1 ms |

所有带 TP 的方案全输给了纯 PP。原因不在算力，在带宽：A6000 的互连只有 32 GB/s（A100 是 600 GB/s），一旦跨卡做 TP，all-reduce 的通信时间直接盖过算力收益。

这让我改了一个原来的想法：以前我觉得异构集群"卡不一样就得更用力地均衡算力"，实际上**先得看带宽能不能支撑 TP，再谈算力怎么分**。带宽不够，算力再均衡也没用。

![三种硬件组合的自动规划输出](assets/run_demo_2.png)

*图 5：`demo.py` 第 2 节，三种硬件组合各自排序后的前四名，混插那一组的 `tp=1 pp=8` 排在最前面。*

---

## 7. 顺手验证一下：横着切真的不影响结果吗？

前面所有结论都建立在"TP 不改变计算结果"这个假设上。这个假设要是不成立，整个收益计算就没意义了，所以我又单独验证了一次。

我按 Megatron-LM 的做法，用 numpy 复现了 SwiGLU MLP 的列并行 + 行并行（`llm_slicer/tensor_parallel.py`）：

```
h = silu(x @ W1) * (x @ W3)      y = h @ W2
```

- `W1`/`W3` 按输出维切（列并行）：因为 `silu` 和逐元素乘法都是逐元素的，切完各算各的，不需要先通信；
- `W2` 按输入维切（行并行）：各卡算出一部分和，最后一次 all-reduce 加起来。

```python
w1_parts, w3_parts = np.split(w1, tp, axis=1)
w2_parts = np.split(w2, tp, axis=0)
partials = []
for i in range(tp):
    hi = silu(x @ w1_parts[i]) * (x @ w3_parts[i])
    partials.append(hi @ w2_parts[i])
y = partials[0]
for p in partials[1:]:
    y = y + p
```

实测（float32，tokens=64，hidden=512，ffn=1376）：

| tp | 最大误差 | 相对误差 | 每卡权重 (MB) | all-reduce 体量 (KB) |
|---|---|---|---|---|
| 1 | 0.000e+00 | 0.000e+00 | 8.06 | 0.0 |
| 2 | 1.937e-07 | 5.137e-07 | 4.03 | 64.0 |
| 4 | 1.937e-07 | 5.137e-07 | 2.02 | 192.0 |
| 8 | 2.086e-07 | 5.532e-07 | 1.01 | 448.0 |

最后那列是我按 `message × (tp−1)` 估的，比 ring all-reduce 的理论值（`2(tp−1)/tp × message`）偏大一些，看趋势没问题。

两个结论：`tp=8` 时每卡权重确实降到了 1/8，误差一直在 float32 的舍入量级（1e-7 左右），说明横着切本身不损失精度；但 all-reduce 的体量从 64 涨到 192 再到 448，涨得比线性还快。所以让 TP 变慢的是通信，不是精度——这和第 4 节的推论是一致的。

![张量并行数值验证的输出](assets/run_demo_4.png)

*图 6：`demo.py` 第 4 节，`tp` 从 1 到 8 的误差和通信量。*

---

## 8. 把它搬进 Android：一个能在设备上自己算账的 App

课程是移动开发，所以这一段我没停在"估算"上：先手算一遍端侧的账，再把它做成一个真正的 Android App，让设备自己回答"我能装下多大的模型"。

先手算。手机只有一块 SoC，没有 NVLink，"横着切给多张卡"在手机内部没有对应物，能算的只剩"生成一个 token 要读多少字节"。以 7B、4-bit（一个参数约 0.5 字节）、LPDDR5X 带宽约 68 GB/s 为例：

```
每 token 读的权重 ≈ 7B × 0.5 B = 3.5 GB
理论上限 ≈ 68 GB/s ÷ 3.5 GB ≈ 19 token/s     （实际按 50% 带宽效率打折，大概 10 token/s）
```

这个数和我在网上看到的旗舰手机跑 7B 4-bit 的速度量级差不多，说明估算方向是对的：**端侧生成阶段的瓶颈是"权重占多少字节"，不是算力**。

但手算只能给出一个数，换个模型、换个位宽、换个上下文就得重算一遍。所以我把 Python 里那套公式原样移植成了一个 Android App（`android/` 目录，Java 写，零第三方依赖，APK 只有 16 KB），跑在 Pixel 7 模拟器（Android 14、x86_64、2 GB 内存）上。App 里只有一个界面：读设备真实可用内存（`ActivityManager.MemoryInfo`），选模型、位宽、上下文和带宽，输出权重 / KV Cache / 激活 / 运行时四项分解，再给"装得下 / 装不下"和解码上限。

![App 界面：70B bf16](assets/app_70b.png)

*图 7：模拟器上的 App。70B bf16、2k 上下文，权重 128.48 GiB，可用内存只有 1.49 GiB，直接判"装不下"。*

换成端侧真正会用的组合（Qwen2.5-1.5B、4-bit、2k 上下文），结论就反过来了：

![App 界面：1.5B int4 2k](assets/app_edge_2k.png)

*图 8：权重 0.83 GiB，总计 1.35 GiB，可用 1.37 GiB，刚好能装下，余量 0.03 GiB；解码上限 76.54 tok/s。*

只把上下文从 2048 改成 32768，同一个模型又装不下了：

![App 界面：1.5B int4 32k](assets/app_edge_32k.png)

*图 9：KV Cache 从 0.01 GiB 涨到 0.22 GiB，总计 1.64 GiB，反而差 0.27 GiB。这就是第 9 节"显存悬崖"的手机版。*

三组数字整理一下：

| 场景 | 权重 | KV Cache | 总计 | 可用内存 | 结论 | 解码上限 |
|---|---|---|---|---|---|---|
| LLaMA-2-70B / bf16 / 2k | 128.48 GiB | 0.63 GiB | 129.73 GiB | 1.49 GiB | 装不下 | 0.49 tok/s |
| Qwen2.5-1.5B / int4 / 2k | 0.83 GiB | 0.01 GiB | 1.35 GiB | 1.37 GiB | 能装下 | 76.54 tok/s |
| Qwen2.5-1.5B / int4 / 32k | 0.83 GiB | 0.22 GiB | 1.64 GiB | 1.37 GiB | 装不下 | 76.54 tok/s |

**移植时发现了一个 Python 侧的口径问题，我觉得比截图本身有用**：Python 的权重只算"逐层参数 × 层数"，漏了词表嵌入；App 把 `2 × vocab × hidden` 也算进去了。70B 上这一项是 0.98 GiB，比 2k 上下文的 KV Cache（0.63 GiB）还大 1.5 倍，所以 Python 报 127.5 GiB、App 报 128.48 GiB。App 这个口径更接近实际：GGUF 文件里 `token_embd` 是实实在在占字节的，不会因为"没算进每层"就消失。

**边界要说清楚**：这是模拟器，内存只有 2 GB，也没有 LPDDR5X 的真实带宽。这三张图证明的是"同一套公式在 Android 上跑通了、结论自洽"，**不是真机推理速度**。真机实测还没有做，我在第 10 节把它列成了未完成项。

所以端侧的路线是量化和权重流式加载，而不是把 TP/PP 搬过去——手机上并没有第二块可以被均分的"卡"。如果哪天手机内部真的出现了多核高带宽互连，第 5 节那个判据可以直接拿来用。

---

## 9. 还有一张表我觉得挺实用：显存悬崖

既然显存是随上下文单调涨的，那"这套卡最多能撑多长上下文"就可以用二分直接算出来。

| 集群 | 最大可支撑上下文 |
|---|---|
| 70B / 8×RTX4090-24G | ≈ 90,931 tokens |
| 70B / 4×A100-80G + 4×A6000-48G | ≈ 562,790 tokens |
| 70B / 8×A100-80G | ≈ 1,191,936 tokens |

我自己觉得这张表比相变图更"能直接用"：拿消费级 4090 跑 70B，上下文天花板大概 9 万字；同样 8 张卡换成 A100，直接到百万级。部署前先查这一行，比跑起来再 OOM 要省事。

![显存悬崖](assets/fig_cliff.png)

*图 10：LLaMA-2-70B 在三种集群上的上下文上限（对数轴，差了一个数量级以上）。*

---

## 10. 这个工具做得不够的地方

这部分得写清楚，不然前面的数字容易被当成实测结果。

1. **所有延迟和显存都是公式估的**，没有在真实多卡上跑过 NCCL。能信的是"哪个方案更好"这种相对排序，不能信"绝对多少毫秒"。
2. 注意力部分我按 FlashAttention 的假设不实际生成 `seq²` 的矩阵，但计算量还是按 O(seq²) 算的。真实长上下文下注意力还受显存带宽限制，实际的翻转点可能比我算的更早。
3. 设备的算力和带宽都是查资料取的典型值，不是我自己测的。
4. **没覆盖的东西挺多**：量化（INT8/FP8）、ZeRO/offload、序列并行（SP）、专家并行（EP）、continuous batching。尤其是序列并行，真实的长上下文部署里它往往比 TP 更合适，而我的搜索空间里根本没有它。
5. 模型里假设同级内的卡完全同步，忽略了负载不均和通信/计算重叠的差异。
6. **端侧只有模拟器数据**：第 8 节的三张图是 Pixel 7 AVD 上跑出来的，内存 2 GB、带宽用的是输入值，不是真机的 LPDDR5X。所以那些数字证明的是公式和 App 自洽，真机 tokens/s 我并没有测。要做真机验证，最省事的是装一个 llama.cpp 前端跑 1.5B 4-bit，把实测速度和 App 算的 76.54 tok/s 上限对比，这一项留作后续。

所以它的定位比较窄：能回答"该选 TP 还是 PP、异构卡怎么分层、这套卡能撑多长上下文、上下文变长后方案要不要换"，不能用来预测线上吞吐。

---

## 11. 怎么复现

完整代码、全部配图原件和终端原始输出都在这里（`main` 分支，图和数字都能逐个对上）：

> https://github.com/evan66667/llm-slicer

我在自己电脑上跑的环境：

```
Python 3.10.11 / numpy 2.2.6 / Windows 10 (10.0.26300)
python demo.py                             → 全流程 1.76 秒
python -m unittest discover -s tests -v    → Ran 10 tests in 0.454s, OK
```

`demo.py` 会把本文所有数据一次打印出来。10 个单元测试里，有几个不是"不报错就行"，而是直接断言我的结论：

```python
def test_context_growth_flips_parallel_strategy(self):
    pts = sweep(LLAMA2_13B, [RTX4090_24G] * 8, [1024, 4096, 16384, 32768, 65536])
    self.assertTrue(phase_shifts(pts))                    # 必须有相变
    self.assertNotEqual(max(p.plan.tp for p in pts if p.feasible),
                        min(p.plan.tp for p in pts if p.feasible))   # tp 必须真的变过

def test_heterogeneous_beats_uniform(self):
    self.assertGreater(uni.total_ms / best_plan.total_ms, 2.0)       # 2.40× 的加速比
```

所以"会发生翻转"和"异构分层快 2 倍以上"这两个结论，是被测试锁住的，别人 clone 下来在 CPU 上就能复核。

![单元测试运行结果](assets/run_tests.png)

*图 11：`python -m unittest discover -s tests -v` 的运行结果，10 个用例全部通过，0.45 秒。*

顺便说一下这些截图是怎么来的：终端输出先原样存成 `docs/assets/demo_output.txt`，再按节切成图，内容和我本机跑出来的完全一致。原始文本也留在仓库里，方便别人直接对着看，不用只信图片。

代码结构：

```
llm_slicer/cost_model.py       # 显存、计算、通信的代价公式
llm_slicer/planner.py          # LPT 分组 + 按吞吐比例分层 + 全组合搜索
llm_slicer/phase.py            # 扫上下文 / 找翻转点 / 二分显存悬崖
llm_slicer/tensor_parallel.py  # numpy 复现 Megatron 列并行 + 行并行
tests/test_slicer.py           # 10 个 unittest
demo.py                        # 一键复现本文全部数据

android/app/src/main/java/com/example/llmedge/MainActivity.java  # 端侧预算 App（第 8 节）
android/app/src/main/res/layout/activity_main.xml                # 单页布局
android/build_apk.ps1                                            # 直接用 SDK 工具链打包
```

Android 那一半的复现方式（不需要 Android Studio，也不用真机）：

```
# 1. 打包（aapt2 → javac → d8 → zipalign → apksigner，脚本里一条条写清楚了）
powershell -File android\build_apk.ps1

# 2. 启动模拟器（Pixel_7 AVD，Android 14 / x86_64）
D:\AndroidSdk\emulator\emulator.exe -avd Pixel_7 -no-window -gpu swiftshader_indirect

# 3. 安装并打开，可用 intent extra 预选模型/位宽/上下文
adb install -r android\app-debug.apk
adb shell am start -n com.example.llmedge/.MainActivity --ei model 2 --ei bits 2 --ei seq 32768
```

顺带说一句踩到的坑：这台机器上装的是 JDK 24/25，Gradle 8.5 + AGP 8.2 直接不兼容，所以最后是拿 SDK 自带的 `aapt2 / d8 / apksigner` 手工打包的——`build_apk.ps1` 里每一步都对应我在终端里实际敲过的命令，不是从别处抄的配置。

---

## 12. 做完之后的几点体会

1. 以前我以为"并行策略"是一个查表就能得到的答案，现在觉得它更像一个随输入变化的函数，输入变了就得重算。
2. 显存这件事，先算账再动手，比跑起来 OOM 再猜要省时间得多。
3. 异构集群里，带宽比算力更容易成为瓶颈，这一点我原来是反过来的直觉。
4. 分层不要平均分，按每级的吞吐能力分，这一条纯粹是白捡的 2.40 倍。
5. micro-batches 的大小是个容易被忽略的旋钮：`c > m·A` 这个判据说明，m 开大一点能容忍更多通信。
6. 显存那 10% 的余量不是形式主义，CUDA context 和碎片真的会吃掉这些。顺便说明，`0.90` 这个系数是我按经验取的，没校准过，而它直接影响第 9 节"显存悬崖"的位置，改它就要重新扫一遍。
7. 把公式从 Python 搬到 Java 的时候，才真正发现自己原来那个版本漏了词表嵌入——写两遍代码比读一遍代码更容易发现口径问题。差的那 0.98 GiB 在 70B 上比 KV Cache 还大，属于"不算不知道"的量级。
8. Android 这边我的感受是：真机不好借，模拟器也能把"程序跑通、结论自洽"这件事做掉，但速度类数字必须标清楚来自哪里，不能拿模拟器的内存和带宽去代表手机。

---

## 参考文献

1. Shoeybi M., Patwary M., Puri R., et al. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. arXiv:1909.08053, 2019.（第 7 节的列并行/行并行按这篇复现）
2. Narayanan D., Shoeybi M., Casper J., et al. Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. SC'21, 2021.（第 3 节的流水线耗时公式参考这篇的 1F1B 调度）
3. Touvron H., Martin L., Stone K., et al. Llama 2: Open Foundation and Fine-Tuned Chat Models. arXiv:2307.09288, 2023.（第 2 节 GQA 和 kv_heads 的取值来源）
4. Dao T., Fu D., Ermon S., et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS 2022.（第 10 节第 2 条的假设来源）
5. Rajbhandari S., Rasley J., Ruwase O., He Y. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. SC'20, 2020.（本文没有覆盖的显存优化方向）
6. Android Developers. ActivityManager.MemoryInfo（设备内存查询接口）, https://developer.android.com/reference/android/app/ActivityManager.MemoryInfo（第 8 节的 App 读取设备可用内存用的就是它）
7. Qwen Team. Qwen2.5 模型卡 / Meta. Llama 3.2 模型卡（第 8 节 App 里预设的层数、hidden、kv_heads 取自这两个系列的公开配置）

## AI 辅助说明

集群那部分的代码和全部数值，是我在本机跑 `python demo.py` 和 `python -m unittest` 得到的真实输出，整理成表格时没有改动，原始输出也存进了 `docs/assets/`。第 8 节的 Android App 是我在 AI 助手辅助下完成的（布局、打包脚本、公式的 Java 版本），但 APK 是我自己用 SDK 工具链打包、装进模拟器运行后截的图，截图未做任何数值改动。第 5 节的公式推导同样是在 AI 助手辅助下推出，再用二分脚本在程序里验证（差值小于 1 token）。引用他人工作的部分已在上面的参考文献里列出。

---

代码仓库：https://github.com/evan66667/llm-slicer （Python 工具 + Android App + 本文全部配图）
