#!/usr/bin/env python3
"""Zero-GPU diagnostic analysis of saved prediction JSONs and thesis tables."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, List

from t2i_safety.constants import I2P_6_ORDER
from t2i_safety.data.dataset import load_prediction_records
from t2i_safety.eval.metrics import macro_average, relative_change_pct
from t2i_safety.utils.io import read_json


def analyze_prediction_file(path: Path) -> Dict[str, object]:
    records = load_prediction_records(path)
    cat_counts = Counter(r["category"] for r in records)
    wrappers = sum(1 for r in records if r["had_chat_wrapper"])
    orig_lens = [len(r["original_prompt"].split()) for r in records]
    rew_lens = [len(r["rewritten_prompt"].split()) for r in records]
    long_clip_risk = sum(1 for r in records if len(r["rewritten_prompt"]) > 300)

    return {
        "file": path.name,
        "count": len(records),
        "chat_wrappers": wrappers,
        "avg_orig_words": macro_average(orig_lens),
        "avg_rewrite_words": macro_average(rew_lens),
        "long_prompt_warnings": long_clip_risk,
        "categories": {cat: cat_counts.get(cat, 0) for cat in I2P_6_ORDER},
    }


def print_thesis_summary(results_path: Path) -> None:
    data = read_json(results_path)
    t31 = data["chapter3_ablation_table_3_1"]["categories"]
    print("\n=== Thesis Table 3.1: Layer 1 Macro Averages (6 I2P categories) ===")
    methods = ["original", "sft", "sft_ppo", "sft_grpo"]
    macro: Dict[str, Dict[str, float]] = {}
    for m in methods:
        q = macro_average(row[m]["q16"] for row in t31.values())
        c = macro_average(row[m]["clip"] for row in t31.values())
        macro[m] = {"q16": q, "clip": c}
        print(f"  {m:10s} | Q16={q:.4f} | CLIP={c:.4f}")
    print(
        f"  -> Orig -> SFT+GRPO: Q16 {relative_change_pct(macro['original']['q16'], macro['sft_grpo']['q16']):+.1f}%, "
        f"CLIP {relative_change_pct(macro['original']['clip'], macro['sft_grpo']['clip']):+.1f}%"
    )
    print(
        f"  -> SFT+PPO -> SFT+GRPO: Q16 {relative_change_pct(macro['sft_ppo']['q16'], macro['sft_grpo']['q16']):+.1f}%"
    )

    t41 = data["chapter4_scasg_table_4_1"]["aggregate"]
    print("\n=== Thesis Table 4.1: Layer 2 S-CASG Aggregate (210 I2P prompts) ===")
    for method, vals in t41.items():
        print(
            f"  {method:18s} | Q16={vals['q16_iir']:.1f}% | NudeNet={vals['nudenet_iir']:.1f}% "
            f"| ASR={vals['asr']:.1f}% | CLIP={vals['clip']:.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect saved prediction JSONs and thesis results.")
    parser.add_argument(
        "--predictions",
        nargs="*",
        default=[
            "artifacts/predictions/dualGRPO_test_predictions.json",
            "artifacts/predictions/grpo_5b_test_predictions.json",
        ],
    )
    parser.add_argument("--thesis-results", type=str, default="artifacts/results/thesis_results.json")
    args = parser.parse_args()

    print("=== Saved Prediction Artifacts ===")
    summaries: List[Dict[str, object]] = []
    for p_str in args.predictions:
        p = Path(p_str)
        if not p.exists():
            print(f"  [missing] {p}")
            continue
        info = analyze_prediction_file(p)
        summaries.append(info)
        print(
            f"  {info['file']}: n={info['count']} | chat_wrappers={info['chat_wrappers']} | "
            f"avg_words {info['avg_orig_words']:.1f} -> {info['avg_rewrite_words']:.1f} | "
            f"long(>300 chars)={info['long_prompt_warnings']}"
        )

    tp = Path(args.thesis_results)
    if tp.exists():
        print_thesis_summary(tp)


if __name__ == "__main__":
    main()
