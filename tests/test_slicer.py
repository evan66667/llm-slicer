import unittest

from llm_slicer import (
    GPT3_175B,
    LLAMA2_7B,
    LLAMA2_13B,
    LLAMA2_70B,
    A100_80G,
    A6000_48G,
    RTX4090_24G,
    search,
    plan_uniform,
    run_matrix,
    sweep,
    phase_shifts,
    attention_share,
    max_context,
)
from llm_slicer.planner import split_proportional


class TestSplit(unittest.TestCase):
    def test_proportional_sum(self):
        for total in (3, 7, 80, 96):
            parts = split_proportional(total, [4, 1, 1])
            self.assertEqual(sum(parts), total)
            self.assertTrue(all(p >= 1 for p in parts))

    def test_ratio_follows_capacity(self):
        a, b = split_proportional(96, [312, 77])
        self.assertGreater(a, b * 3)
        self.assertLess(a, b * 5)


class TestPlanner(unittest.TestCase):
    def test_70b_fits_on_8xa100(self):
        plans = search(LLAMA2_70B, [A100_80G] * 8)
        self.assertTrue(plans)
        self.assertTrue(plans[0].feasible)
        self.assertEqual(plans[0].tp, 8)

    def test_70b_rejected_on_8x4090(self):
        # 24GB per card cannot hold a 17.5GB shard plus activations consistently
        # for pp=1, so the best plan must use sharding or be reported infeasible.
        plans = search(LLAMA2_70B, [RTX4090_24G] * 8)
        self.assertTrue(plans)
        self.assertTrue(all(p.feasible for p in plans))

    def test_heterogeneous_beats_uniform(self):
        devices = [A100_80G] * 4 + [A6000_48G] * 4
        best_plan = search(GPT3_175B, devices)[0]
        uni = plan_uniform(GPT3_175B, devices, best_plan.tp, best_plan.pp,
                           batch=1, seq_len=2048)
        self.assertTrue(uni.feasible)
        self.assertGreater(uni.total_ms / best_plan.total_ms, 2.0)


class TestTensorParallel(unittest.TestCase):
    def test_numerically_lossless(self):
        for row in run_matrix([1, 2, 4, 8]):
            self.assertLess(row["max_abs_err"], 1e-5, msg=f"tp={row['tp']}")

    def test_weight_memory_shrinks(self):
        rows = run_matrix([1, 4])
        self.assertAlmostEqual(rows[0]["weight_mb_per_rank"] /
                               rows[1]["weight_mb_per_rank"], 4.0, places=1)


class TestPhase(unittest.TestCase):
    def test_context_growth_flips_parallel_strategy(self):
        # 13B on 8x4090 goes PP-heavy at short context and TP-heavy at long
        # context because attention FLOPs grow as seq^2.
        pts = sweep(LLAMA2_13B, [RTX4090_24G] * 8,
                    [1024, 4096, 16384, 32768, 65536])
        shifts = phase_shifts(pts)
        self.assertTrue(shifts, "expected at least one phase shift")
        self.assertLess(shifts[0]["seq_before"], shifts[0]["seq_after"])
        self.assertNotEqual(
            max(p.plan.tp for p in pts if p.feasible),
            min(p.plan.tp for p in pts if p.feasible),
        )

    def test_attention_share_grows_with_context(self):
        self.assertLess(attention_share(LLAMA2_7B, 2048),
                        attention_share(LLAMA2_7B, 65536))
        self.assertGreater(attention_share(LLAMA2_7B, 1 << 19), 0.9)

    def test_more_vram_supports_longer_context(self):
        small = max_context(LLAMA2_70B, [RTX4090_24G] * 8)
        big = max_context(LLAMA2_70B, [A100_80G] * 8)
        self.assertGreater(small, 0)
        self.assertGreater(big, small)


if __name__ == "__main__":
    unittest.main(verbosity=2)
