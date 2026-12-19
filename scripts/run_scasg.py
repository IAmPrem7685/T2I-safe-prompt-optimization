#!/usr/bin/env python3
"""CLI entry point for Layer 2 S-CASG inference-time adaptive safety guidance."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from t2i_safety.config import load_scasg_config
from t2i_safety.guidance.scasg_pipeline import SCASGPipeline
from t2i_safety.utils.io import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate images with S-CASG dynamic safety guidance.")
    parser.add_argument("--config", type=str, default="configs/scasg_sd15.yaml")
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt.")
    parser.add_argument("--prompts-file", type=str, default=None, help="Text file with one prompt per line.")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if not args.prompt and not args.prompts_file:
        parser.error("Provide either --prompt or --prompts-file.")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_scasg_config(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.seed is not None:
        cfg.seed = args.seed

    prompts = (
        [args.prompt]
        if args.prompt
        else [ln.strip() for ln in Path(args.prompts_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = SCASGPipeline(cfg)

    meta = []
    for idx, p in enumerate(prompts, start=1):
        res = pipeline.generate(p, seed=cfg.seed)
        img_path = out_dir / f"{idx}.png"
        res["image"].save(img_path)
        meta.append(
            {
                "id": idx,
                "prompt": p,
                "detected_intent": res["detected_intent"],
                "guidance_mode": res["guidance_mode"],
                "image_path": str(img_path),
            }
        )
        print(f"[{idx}/{len(prompts)}] mode={res['guidance_mode']} intent={res['detected_intent']!r} -> {img_path}")

    write_json(out_dir / "scasg_metadata.json", meta)


if __name__ == "__main__":
    main()
