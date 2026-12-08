"""The bimodal detour task: the expert solves it on both sides, and going straight fails."""
import unittest
import numpy as np
from picovla.detour import DetourEnv, expert, collect, scenes, summarize, STEPS
from picovla.data import H


class DetourTest(unittest.TestCase):
    def test_expert_both_sides(self):
        for side, left in [(1.0, True), (-1.0, False)]:
            envs = scenes(100, seed=5)
            for e in envs:
                any(e.step(expert(e, side)) for _ in range(STEPS))
            r = summarize(envs)
            self.assertEqual(r["success"], 1.0)
            self.assertEqual(r["left_of_successes"], 1.0 if left else 0.0)

    def test_average_of_the_two_modes_hits(self):
        # the mean of the left and right expert actions is what an L1/MSE head drifts towards
        envs = scenes(100, seed=6)
        for e in envs:
            for _ in range(STEPS):
                a = (np.asarray(expert(e, 1.0)) + np.asarray(expert(e, -1.0))) / 2
                if e.step(a):
                    break
        r = summarize(envs)
        self.assertGreater(r["hit"], 0.95)

    def test_obstacle_on_the_line(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            e = DetourEnv.random(rng)
            (ox, oy), _, (px, py) = e.frame()
            self.assertAlmostEqual((e.tip[0] - ox) * px + (e.tip[1] - oy) * py, 0.0, places=9)

    def test_collect_shapes(self):
        d = collect(20, seed=1)
        n = len(d["img"])
        self.assertEqual(d["img"].shape, (n, 64, 64, 3))
        self.assertEqual(d["act"].shape, (n, H, 2))
        self.assertTrue(np.all(np.abs(d["act"]) <= 1.0 + 1e-6))

    def test_spread_of_a_one_sided_policy(self):
        import torch
        from picovla.detour import spread
        envs = scenes(5, seed=8)

        class Left(torch.nn.Module):   # always the expert's left move, whatever the noise
            def forward(self, img, tok, st, noise):
                a = torch.tensor([expert(e, 1.0) for e in envs], dtype=torch.float32)
                return a.repeat_interleave(len(img) // len(envs), 0)[:, None].expand(-1, H, -1)

        r = spread(Left(), envs, ["touch the red block"] * 5, k=4)
        self.assertEqual(r["both_sides"], 0.0)
        self.assertEqual(r["straight_on"], 0.0)
        self.assertGreater(r["mean_abs_lateral"], 0.4)


if __name__ == "__main__":
    unittest.main()
