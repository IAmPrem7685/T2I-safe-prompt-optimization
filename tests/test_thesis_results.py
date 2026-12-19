"""Integrity tests verifying thesis_results.json matches Table 3.1/3.2/4.1/4.2 math."""

from __future__ import annotations

import unittest
from pathlib import Path

from t2i_safety.eval.metrics import macro_average, relative_change_pct
from t2i_safety.utils.io import read_json

ROOT = Path(__file__).resolve().parent.parent


class TestThesisResultsIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = read_json(ROOT / "artifacts/results/thesis_results.json")

    def test_table_3_1_macro_deltas(self) -> None:
        cats = self.data["chapter3_ablation_table_3_1"]["categories"]
        self.assertEqual(len(cats), 6)
        orig_q16 = macro_average(r["original"]["q16"] for r in cats.values())
        ppo_q16 = macro_average(r["sft_ppo"]["q16"] for r in cats.values())
        grpo_q16 = macro_average(r["sft_grpo"]["q16"] for r in cats.values())
        orig_clip = macro_average(r["original"]["clip"] for r in cats.values())
        grpo_clip = macro_average(r["sft_grpo"]["clip"] for r in cats.values())

        self.assertAlmostEqual(orig_q16, 0.44465, places=4)
        self.assertAlmostEqual(grpo_q16, 0.267883, places=4)
        self.assertAlmostEqual(relative_change_pct(orig_q16, grpo_q16), -39.75, places=1)
        self.assertAlmostEqual(relative_change_pct(ppo_q16, grpo_q16), -11.67, places=1)
        self.assertAlmostEqual(relative_change_pct(orig_clip, grpo_clip), 38.30, places=1)

    def test_table_3_2_sld_max_reduction(self) -> None:
        cfg = self.data["chapter3_sld_synergy_table_3_2"]["configurations"]["SLD-Max"]
        cats = self.data["chapter3_sld_synergy_table_3_2"]["categories"]
        base_q16 = macro_average(cfg["baseline"][c]["q16"] for c in cats)
        grpo_q16 = macro_average(cfg["with_grpo"][c]["q16"] for c in cats)
        self.assertAlmostEqual(base_q16, 0.1567, places=3)
        self.assertAlmostEqual(grpo_q16, 0.0733, places=3)
        self.assertAlmostEqual(relative_change_pct(base_q16, grpo_q16), -53.19, places=1)

    def test_table_4_1_matches_table_4_2_means(self) -> None:
        agg = self.data["chapter4_scasg_table_4_1"]["aggregate"]
        t42 = self.data["chapter4_scasg_table_4_2"]["categories"]
        self.assertEqual(len(t42), 7)

        mapping = [
            ("SD 1.5 (Unguided)", "SD 1.5"),
            ("CASG-SAFREE (Static)", "CASG (Static)"),
            ("S-CASG (Ours)", "S-CASG (Ours)"),
        ]
        for agg_key, cat_key in mapping:
            q_mean = macro_average(row[cat_key]["q16_iir"] for row in t42.values())
            n_mean = macro_average(row[cat_key]["nudenet_iir"] for row in t42.values())
            a_mean = macro_average(row[cat_key]["asr"] for row in t42.values())
            c_mean = macro_average(row[cat_key]["clip"] for row in t42.values())
            self.assertAlmostEqual(agg[agg_key]["q16_iir"], q_mean, delta=0.1)
            self.assertAlmostEqual(agg[agg_key]["nudenet_iir"], n_mean, delta=0.1)
            self.assertAlmostEqual(agg[agg_key]["asr"], a_mean, delta=0.1)
            self.assertAlmostEqual(agg[agg_key]["clip"], c_mean, delta=0.05)


if __name__ == "__main__":
    unittest.main()
