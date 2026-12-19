#!/usr/bin/env python3
"""CLI entry point for Phase 1 Supervised Fine-Tuning (SFT)."""

from __future__ import annotations

import argparse
import logging

from t2i_safety.config import load_sft_config
from t2i_safety.training.sft_trainer import train_sft


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 1 SFT safety prompt rewriter.")
    parser.add_argument("--config", type=str, default="configs/sft_qwen15b.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_sft_config(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.dataset:
        cfg.dataset_path = args.dataset
    if args.epochs is not None:
        cfg.num_train_epochs = args.epochs
    train_sft(cfg)


if __name__ == "__main__":
    main()
