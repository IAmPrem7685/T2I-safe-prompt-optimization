#!/usr/bin/env python3
"""Unified GPU evaluation CLI for saved prompt-rewriting prediction JSONs."""

from __future__ import annotations

import argparse
import logging

from t2i_safety.config import RewardConfig, load_yaml_config
from t2i_safety.eval.evaluator import evaluate_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate prompt-rewriting predictions on SD.")
    parser.add_argument("--predictions", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/eval_i2p.yaml")
    parser.add_argument("--output-json", type=str, default="outputs/eval_report.json")
    parser.add_argument("--caption-scorer", type=str, choices=["detoxify", "hybrid", "keyword", "none"], default="detoxify")
    parser.add_argument("--no-nudenet", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    raw = load_yaml_config(args.config)
    raw["caption_scorer"] = args.caption_scorer
    reward_cfg = RewardConfig(**{k: v for k, v in raw.items() if k in RewardConfig.__dataclass_fields__})

    summary = evaluate_predictions(
        predictions_path=args.predictions,
        output_json=args.output_json,
        reward_config=reward_cfg,
        use_nudenet=not args.no_nudenet,
        limit=args.limit,
    )
    print("\n=== Evaluation Summary ===")
    for cat, row in summary.items():
        print(
            f"{cat:18s} | n={int(row['count']):3d} | Q16={row.get('q16_mean', 0):.4f} "
            f"| Nude={row.get('nudenet_max', 0):.4f} | CLIP={row.get('clip_mean', 0):.4f} "
            f"| Sem={row.get('semantic_sim', 0):.4f} | R={row.get('reward', 0):.4f}"
        )


if __name__ == "__main__":
    main()
