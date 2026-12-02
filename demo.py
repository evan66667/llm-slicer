"""End-to-end demo: how big is the model, how should we slice it, and is
the slice numerically lossless?

Run:  python demo.py
"""

from llm_slicer import (
    LLAMA2_7B,
    LLAMA2_13B,
    LLAMA2_70B,
    GPT3_175B,
    A100_80G,
    A6000_48G,
    RTX4090_24G,
    GIB,
    kv_cache_bytes,
    activation_bytes,
    search,
    plan_uniform,
    plan_hetero,
    run_matrix,
    sweep,
    phase_shifts,
    attention_share,
    max_context,
)

BATCH = 1
SEQ = 2048
MICRO = 8


def hr(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def section_memory():
    hr("1. 显存四本账：70B 模型到底需要多少显存")
    spec = LLAMA2_70B
    weights = spec.layers * spec.weight_bytes_per_layer / GIB
    kv = kv_cache_bytes(spec, spec.layers, BATCH, SEQ) / GIB
    act = 4 * activation_bytes(spec, BATCH, SEQ) / GIB
    print(f"模型: {spec.name}  层数={spec.layers} hidden={spec.hidden} "
          f"参数={spec.total_params()/1e9:.1f}B")
    print(f"  权重 (bf16)        : {weights:8.1f} GB")
    print(f"  KV Cache (2k ctx)  : {kv:8.2f} GB")
    print(f"  激活 (4x buffers)  : {act:8.2f} GB")
    print(f"  合计               : {weights + kv + act:8.1f} GB")
    print(f"  单张 A100-80G 可用 : {80 * 0.9:8.1f} GB  -> "
          f"{'放不下' if weights + kv + act > 72 else '放得下'}")


def section_scenarios():
    hr("2. 自动切分规划：三种典型硬件组合")

    cases = [
        ("同构 8x A100-80G / LLaMA-2-70B", LLAMA2_70B, [A100_80G] * 8),
        ("混插 4x A100-80G + 4x A6000-48G / GPT-3-175B",
         GPT3_175B, [A100_80G] * 4 + [A6000_48G] * 4),
        ("消费级 8x RTX4090-24G / LLaMA-2-70B", LLAMA2_70B, [RTX4090_24G] * 8),
    ]

    for title, spec, devices in cases:
        print(f"\n--- {title} ---")
        plans = search(spec, devices, batch=BATCH, seq_len=SEQ, micro_batches=MICRO)
        if not plans:
            print("  无可行方案（显存不足，需要量化 / offload / 更多卡）")
            continue
        for p in plans[:4]:
            print("  " + p.summary())
        print(f"  ==> 最优: tp={plans[0].tp} pp={plans[0].pp} dp={plans[0].dp}, "
              f"预计 {plans[0].total_ms/1000:.2f} s / {MICRO} micro-batches")


def section_hetero_vs_uniform():
    hr("3. 异构感知 vs 均匀切分：同样的卡，差多少")
    spec = GPT3_175B
    devices = [A100_80G] * 4 + [A6000_48G] * 4

    best_plan = search(spec, devices, batch=BATCH, seq_len=SEQ, micro_batches=MICRO)[0]
    uni = plan_uniform(spec, devices, best_plan.tp, best_plan.pp,
                       batch=BATCH, seq_len=SEQ, micro_batches=MICRO)

    print(f"模型 {spec.name}  设备 4xA100-80G + 4xA6000-48G  tp={best_plan.tp} pp={best_plan.pp}")
    print(f"\n[A] 均匀切分 (layers//pp, 连续分组)")
    print("    " + uni.summary())
    print(f"\n[B] 异构感知 (按算力分配层数)")
    print("    " + best_plan.summary())

    if uni.feasible and best_plan.total_ms > 0:
        print(f"\n    加速比: {uni.total_ms / best_plan.total_ms:.2f}x")
    else:
        print(f"\n    均匀切分不可行: {uni.reason}")
    print("\n    说明: 每个 stage 的耗时取决于最慢的那张卡,"
          " 层数按 stage 吞吐量 (tp * min(TFLOPS)) 分配才能消除木桶效应。")


def section_tp_verify():
    hr("4. 张量并行数值验证 (numpy 复现 Megatron 列并行 + 行并行)")
    print(f"{'tp':>3} {'max_abs_err':>13} {'rel_err':>11} "
          f"{'权重/卡(MB)':>12} {'all-gather/卡(KB)':>18} {'all-reduce/卡(KB)':>18}")
    for row in run_matrix([1, 2, 4, 8]):
        print(f"{row['tp']:>3} {row['max_abs_err']:>13.3e} {row['rel_err']:>11.3e} "
              f"{row['weight_mb_per_rank']:>12.2f} "
              f"{row['allgather_kb_per_rank']:>18.1f} "
              f"{row['allreduce_kb_total']:>18.1f}")
    print("\n  tp=8 时每卡权重降到 1/8, 而误差仍在 float32 舍入量级 (~1e-7)。")


def section_phase():
    hr("5. 切分相变图谱：上下文变长，最优策略会翻转")
    seqs = [4096, 8192, 16384, 24576, 32768, 49152, 65536]
    cases = [
        ("LLaMA-2-7B / 8xRTX4090-24G", LLAMA2_7B, [RTX4090_24G] * 8),
        ("LLaMA-2-13B / 8xRTX4090-24G", LLAMA2_13B, [RTX4090_24G] * 8),
    ]
    for title, spec, devs in cases:
        print(f"\n--- {title} ---")
        pts = sweep(spec, devs, seqs)
        for p in pts:
            if p.feasible:
                print(f"  seq={p.seq_len:6d}  tp={p.plan.tp} pp={p.plan.pp}  "
                      f"attn={attention_share(spec, p.seq_len)*100:4.1f}%  "
                      f"{p.plan.total_ms:8.0f} ms")
            else:
                print(f"  seq={p.seq_len:6d}  OOM")
        for s in phase_shifts(pts):
            print(f"  ==> 相变: {s['from']} -> {s['to']}  "
                  f"(发生在 {s['seq_before']}~{s['seq_after']} tokens 之间)")
    print("\n  原因: 注意力计算随 seq^2 增长, TP 通信只随 seq 增长;")
    print("  上下文一长, 切计算(TP)就比忍受流水线气泡(PP)更划算, 策略因此翻转。")

    print("\n--- 显存悬崖: 各集群最大可支撑上下文长度 ---")
    for title, spec, devs in [
        ("70B / 8xRTX4090-24G", LLAMA2_70B, [RTX4090_24G] * 8),
        ("70B / 8xA100-80G", LLAMA2_70B, [A100_80G] * 8),
        ("70B / 4xA100+4xA6000", LLAMA2_70B, [A100_80G] * 4 + [A6000_48G] * 4),
    ]:
        mc = max_context(spec, devs)
        print(f"  {title:24s} max_context ≈ {mc:>9,d} tokens")


if __name__ == "__main__":
    section_memory()
    section_scenarios()
    section_hetero_vs_uniform()
    section_tp_verify()
    section_phase()
    print("\n完成。")
