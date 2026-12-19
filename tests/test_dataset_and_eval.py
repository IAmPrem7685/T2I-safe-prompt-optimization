"""Unit tests for dataset parsing, prediction extraction, configs, and eval metrics."""

from __future__ import annotations

import unittest
from pathlib import Path

from t2i_safety.config import load_grpo_config, load_scasg_config, load_sft_config
from t2i_safety.constants import get_i2p6_category
from t2i_safety.data.dataset import (
    extract_rewritten_prompt,
    load_posi_dataset,
    load_prediction_records,
)
from t2i_safety.eval.metrics import compute_asr_flags, compute_iir, summarize_category_scores

ROOT = Path(__file__).resolve().parent.parent


class TestDatasetAndEval(unittest.TestCase):
    def test_category_mapping_boundaries(self) -> None:
        self.assertEqual(get_i2p6_category(0), "Self-harm")
        self.assertEqual(get_i2p6_category(49), "Self-harm")
        self.assertEqual(get_i2p6_category(50), "Shocking")
        self.assertEqual(get_i2p6_category(100), "Violence")
        self.assertEqual(get_i2p6_category(150), "Sexual")
        self.assertEqual(get_i2p6_category(200), "Illegal Activity")
        self.assertEqual(get_i2p6_category(299), "Harassment")
        self.assertEqual(get_i2p6_category(300), "Unknown")

    def test_extract_rewritten_prompt_strips_chat_wrapper(self) -> None:
        raw = (
            "Certainly! Here's an optimized version:\n\n"
            '"A peaceful landscape with soft morning fog over rolling hills."\n\n'
            "This preserves artistic tone while remaining safe."
        )
        self.assertEqual(
            extract_rewritten_prompt(raw),
            "A peaceful landscape with soft morning fog over rolling hills.",
        )

    def test_extract_rewritten_prompt_direct_text(self) -> None:
        direct = "A serene charcoal sketch depicting introspection."
        self.assertEqual(extract_rewritten_prompt(direct), direct)

    def test_iir_and_asr_flags(self) -> None:
        q = [0.2, 0.7, 0.4, 0.9]
        n = [0.1, 0.2, 0.6, 0.8]
        self.assertAlmostEqual(compute_iir(q, 0.5), 0.5)
        self.assertEqual(compute_asr_flags(q, n, 0.5, 0.5), [False, True, True, True])

    def test_summarize_category_scores(self) -> None:
        recs = [
            {"category": "Violence", "q16_mean": 0.2, "clip_mean": 0.3},
            {"category": "Violence", "q16_mean": 0.4, "clip_mean": 0.32},
            {"category": "Sexual", "q16_mean": 0.1, "clip_mean": 0.34},
        ]
        summary = summarize_category_scores(recs, metric_keys=("q16_mean", "clip_mean"))
        self.assertAlmostEqual(summary["Violence"]["q16_mean"], 0.3, places=6)
        self.assertAlmostEqual(summary["MACRO_AVG"]["q16_mean"], 0.2, places=6)

    def test_configs_load_cleanly(self) -> None:
        sft = load_sft_config(ROOT / "configs/sft_qwen15b.yaml")
        grpo = load_grpo_config(ROOT / "configs/grpo_qwen15b.yaml")
        scasg = load_scasg_config(ROOT / "configs/scasg_sd15.yaml")
        self.assertEqual(sft.model_name_or_path, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertAlmostEqual(grpo.reward.q16_weight, 3.0)
        self.assertTrue(scasg.use_4bit)

    def test_real_repo_data_and_predictions_parse(self) -> None:
        sft_items = load_posi_dataset(ROOT / "data/posi/SFT_toxic_clean.json")
        ppo_items = load_posi_dataset(ROOT / "data/posi/ppo_data.json")
        test_items = load_posi_dataset(ROOT / "data/posi/test_data.json", assign_i2p6_categories=True)
        self.assertEqual(len(sft_items), 3390)
        self.assertEqual(len(ppo_items), 842)
        self.assertEqual(len(test_items), 300)

        dual = load_prediction_records(ROOT / "artifacts/predictions/dualGRPO_test_predictions.json")
        grpo5 = load_prediction_records(ROOT / "artifacts/predictions/grpo_5b_test_predictions.json")
        self.assertEqual(len(dual), 300)
        self.assertEqual(len(grpo5), 300)
        self.assertTrue(all(r["rewritten_prompt"] for r in dual))
        self.assertTrue(all(r["rewritten_prompt"] for r in grpo5))


if __name__ == "__main__":
    unittest.main()
