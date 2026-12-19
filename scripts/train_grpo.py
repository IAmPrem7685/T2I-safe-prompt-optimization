#!/usr/bin/env python3
"""CLI entry point for Phase 2 Multi-Signal GRPO prompt-rewriting refinement."""

from __future__ import annotations

import argparse
import logging

from t2i_safety.config import load_grpo_config
from t2i_safety.training.grpo_trainer import train_grpo


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2 Multi-Signal GRPO rewriter.")
    parser.add_argument("--config", type=str, default="configs/grpo_qwen15b.yaml")
    parser.add_argument("--sft-adapter", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--caption-scorer", type=str, choices=["detoxify", "hybrid", "keyword", "none"], default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--max-prompts", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_grpo_config(args.config)
    if args.sft_adapter:
        cfg.sft_adapter_path = args.sft_adapter
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.caption_scorer:
        cfg.reward.caption_scorer = args.caption_scorer
    if args.group_size is not None:
        cfg.group_size = args.group_size
    train_grpo(cfg, max_prompts=args.max_prompts)


if __name__ == "__main__":
    main()
