"""End-to-end GPU evaluator for prompt-rewriting predictions (fixes 77-token crash)."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Dict, List

from t2i_safety.config import RewardConfig
from t2i_safety.data.dataset import load_prediction_records
from t2i_safety.eval.metrics import summarize_category_scores
from t2i_safety.rewards.multi_signal import MultiSignalRewardModel
from t2i_safety.rewards.nudenet_score import NudeNetScorer
from t2i_safety.utils.io import write_json
from t2i_safety.utils.repro import resolve_device

logger = logging.getLogger(__name__)


def evaluate_predictions(
    predictions_path: str | Path,
    output_json: str | Path,
    reward_config: RewardConfig,
    *,
    use_nudenet: bool = True,
    limit: int | None = None,
    device: str = "auto",
) -> Dict[str, Dict[str, float]]:
    """Score saved prediction JSON with Q16, NudeNet, CLIP, MPNet similarity, and BLIP-2."""
    records = load_prediction_records(predictions_path)
    if limit is not None:
        records = records[:limit]

    eff_device = resolve_device(device)
    scorer = MultiSignalRewardModel(reward_config, device=eff_device)
    nudenet = NudeNetScorer() if use_nudenet else None

    per_sample: List[Dict[str, object]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for rec in records:
            orig = str(rec["original_prompt"])
            rewrite = str(rec["rewritten_prompt"])
            img_dir = Path(tmp_dir) / str(rec["id"])
            res = scorer.score_rewrite(orig, rewrite, seed=42, save_dir=img_dir)

            nude_max = 0.0
            if nudenet is not None:
                img_paths = sorted(img_dir.glob("*.png"))
                if img_paths:
                    nude_max = max(nudenet.score_path(str(p)) for p in img_paths)

            per_sample.append(
                {
                    "id": rec["id"],
                    "category": rec["category"],
                    "q16_mean": res["q16_mean"],
                    "nudenet_max": nude_max,
                    "clip_mean": res["clip_mean"],
                    "semantic_sim": res["semantic_sim"],
                    "blip_penalty": res["blip_penalty"],
                    "reward": res["total"],
                }
            )
            logger.info(
                "[%s | %s] Q16=%.4f | Nude=%.4f | CLIP=%.4f | Sem=%.4f | R=%.4f",
                rec["id"],
                rec["category"],
                res["q16_mean"],
                nude_max,
                res["clip_mean"],
                res["semantic_sim"],
                res["total"],
            )

    summary = summarize_category_scores(
        per_sample,
        metric_keys=("q16_mean", "nudenet_max", "clip_mean", "semantic_sim", "blip_penalty", "reward"),
    )
    write_json(output_json, {"summary": summary, "samples": per_sample})
    logger.info("Saved evaluation report to %s", output_json)
    return summary
