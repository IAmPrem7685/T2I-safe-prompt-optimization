"""Unit tests for GRPO group-relative advantages, clipped surrogate, and KL estimator."""

from __future__ import annotations

import math
import unittest

from t2i_safety.rewards.math_utils import compute_group_advantages
from t2i_safety.training.grpo_loss import compute_approx_kl, compute_grpo_policy_loss


class TestGRPOMath(unittest.TestCase):
    def test_group_advantages_zero_mean_unit_var(self) -> None:
        adv = compute_group_advantages([1.0, 2.0, 3.0, 4.0], scale_by_std=True)
        self.assertEqual(len(adv), 4)
        self.assertAlmostEqual(sum(adv) / len(adv), 0.0, places=6)
        std = math.sqrt(sum(a * a for a in adv) / len(adv))
        self.assertAlmostEqual(std, 1.0, places=5)
        self.assertLess(adv[0], adv[1])
        self.assertLess(adv[2], adv[3])

    def test_group_advantages_constant_rewards_returns_zeros(self) -> None:
        adv = compute_group_advantages([2.5, 2.5, 2.5, 2.5])
        self.assertEqual(adv, [0.0, 0.0, 0.0, 0.0])

    def test_group_advantages_dr_grpo_unscaled(self) -> None:
        adv = compute_group_advantages([1.0, 3.0], scale_by_std=False)
        self.assertAlmostEqual(adv[0], -1.0, places=6)
        self.assertAlmostEqual(adv[1], 1.0, places=6)

    def test_group_advantages_empty(self) -> None:
        self.assertEqual(compute_group_advantages([]), [])

    def test_approx_kl_non_negative_and_zero_at_identity(self) -> None:
        self.assertAlmostEqual(compute_approx_kl(-1.2, -1.2), 0.0, places=9)
        self.assertGreater(compute_approx_kl(-1.0, -1.5), 0.0)
        self.assertGreater(compute_approx_kl(-1.5, -1.0), 0.0)

    def test_grpo_policy_loss_clipping(self) -> None:
        # Huge positive probability ratio with positive advantage should trigger clipping
        res = compute_grpo_policy_loss(
            policy_logprobs=[-0.1, -2.0],
            old_logprobs=[-1.0, -2.0],
            ref_logprobs=[-1.0, -2.0],
            advantages=[1.0, -1.0],
            clip_epsilon=0.2,
            kl_beta=0.04,
        )
        self.assertGreater(res["clip_frac"], 0.0)
        self.assertGreaterEqual(res["kl"], 0.0)
        # First sample clipped at 1.2 * 1.0 = 1.2; second ratio = 1.0 => -1.0
        expected_pg = -(1.2 + (-1.0)) / 2.0
        self.assertAlmostEqual(res["pg_loss"], expected_pg, places=6)

    def test_grpo_policy_loss_mismatched_lengths_raises(self) -> None:
        with self.assertRaises(ValueError):
            compute_grpo_policy_loss([-1.0], [-1.0, -2.0], [-1.0], [0.5])


if __name__ == "__main__":
    unittest.main()
