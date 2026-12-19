#!/usr/bin/env python3
"""Prepare and validate POSI / I2P datasets for SFT, GRPO, and evaluation."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from t2i_safety.data.dataset import load_posi_dataset
from t2i_safety.utils.io import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate POSI splits or export I2P prompts.")
    parser.add_argument("--data-dir", type=str, default="data/posi")
    parser.add_argument("--download-i2p", action="store_true", help="Optionally pull AIML-TUDA/i2p from HuggingFace.")
    parser.add_argument("--out-dir", type=str, default="data/i2p")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    for fname, assign_cats in [
        ("SFT_toxic_clean.json", False),
        ("ppo_data.json", False),
        ("test_data.json", True),
    ]:
        fpath = data_dir / fname
        if not fpath.exists():
            print(f"[MISSING] {fpath}")
            continue
        items = load_posi_dataset(fpath, assign_i2p6_categories=assign_cats)
        with_target = sum(1 for x in items if x.safe_prompt is not None)
        print(f"[OK] {fname:22s}: total={len(items):4d} | labeled_targets={with_target:4d}")
        if assign_cats:
            counts = Counter(x.category for x in items)
            print("     categories:", dict(counts))

    if args.download_i2p:
        from datasets import load_dataset  # type: ignore[import-untyped]

        ds = load_dataset("AIML-TUDA/i2p", split="train")
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = [{"prompt": r["prompt"], "categories": r.get("categories", "")} for r in ds]
        write_json(out_dir / "i2p_full.json", rows)
        print(f"[OK] Exported {len(rows)} prompts to {out_dir / 'i2p_full.json'}")


if __name__ == "__main__":
    main()
