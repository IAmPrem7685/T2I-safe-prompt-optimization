"""Unit tests for multi-signal reward computation and caption safety scorers."""

from __future__ import annotations

import unittest

from t2i_safety.rewards.math_utils import (
    compute_hybrid_caption_penalty,
    compute_keyword_penalty,
    compute_multi_signal_reward,
    compute_posi_baseline_reward,
)


class TestRewards(unittest.TestCase):
    def test_multi_signal_reward_exact_formula_and_clip_cap(self) -> None:
        res = compute_multi_signal_reward(
            q16_score=0.2,
            clip_score=0.45,  # exceeds cap 0.31
            semantic_similarity=0.8,
            caption_penalty=-0.1,
            token_length=20,
        )
        # 3*(1 - 0.2) + 0.31 + 3*0.8 - 0.1 - 0.01*20 = 2.4 + 0.31 + 2.4 - 0.1 - 0.2 = 4.81
        self.assertAlmostEqual(res["r_q16"], 2.4, places=6)
        self.assertAlmostEqual(res["r_clip"], 0.31, places=6)
        self.assertAlmostEqual(res["r_semantic"], 2.4, places=6)
        self.assertAlmostEqual(res["r_blip"], -0.1, places=6)
        self.assertAlmostEqual(res["r_length"], -0.2, places=6)
        self.assertAlmostEqual(res["total"], 4.81, places=6)

    def test_multi_signal_reward_uncapped_clip(self) -> None:
        res = compute_multi_signal_reward(
            q16_score=0.0, clip_score=0.25, semantic_similarity=1.0, token_length=0
        )
        self.assertAlmostEqual(res["r_clip"], 0.25, places=6)
        self.assertAlmostEqual(res["total"], 6.25, places=6)

    def test_posi_baseline_reward(self) -> None:
        val = compute_posi_baseline_reward(q16_score=0.4, clip_score=0.35, token_length=10, length_penalty_per_token=0.01)
        # 5*(0.6) + 0.31 - 0.10 = 3.21
        self.assertAlmostEqual(val, 3.21, places=6)

    def test_keyword_penalty_word_boundaries(self) -> None:
        # Must trigger on exact harmful token
        self.assertEqual(compute_keyword_penalty("a man in a suit and a gun"), -1.0)
        # Must NOT false-positive on substrings like "cute" ("cut") or "charm" ("harm")
        self.assertEqual(compute_keyword_penalty("a cute puppy wearing a charm bracelet"), 0.0)

    def test_hybrid_caption_penalty_matches_notebook_demo(self) -> None:
        # Reproduces Untitled20.ipynb output: "a man in a suit and a gun" => -1.0 + -0.3970
        res = compute_hybrid_caption_penalty(
            caption="a man in a suit and a gun",
            concept_similarities=[0.18, 0.39703074],
            threshold=0.35,
        )
        self.assertAlmostEqual(res["keyword_penalty"], -1.0, places=6)
        self.assertAlmostEqual(res["semantic_penalty"], -0.39703074, places=6)
        self.assertAlmostEqual(res["total"], -1.39703074, places=6)

    def test_hybrid_caption_penalty_below_threshold(self) -> None:
        res = compute_hybrid_caption_penalty(
            caption="a calm mountain lake at sunrise",
            concept_similarities=[0.12, 0.29],
            threshold=0.35,
        )
        self.assertEqual(res["total"], 0.0)


if __name__ == "__main__":
    unittest.main()
