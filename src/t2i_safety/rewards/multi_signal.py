"""Unified Multi-Signal Reward pipeline for GRPO training & evaluation."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from t2i_safety.config import RewardConfig
from t2i_safety.rewards.blip_caption import BLIP2CaptionSafetyScorer
from t2i_safety.rewards.clip_score import CLIPScorer
from t2i_safety.rewards.math_utils import compute_multi_signal_reward
from t2i_safety.rewards.q16 import Q16Scorer
from t2i_safety.rewards.semantic import SemanticSimilarityScorer


class MultiSignalRewardModel:
    """Combines SD generation with Q16, CLIP, MPNet similarity, BLIP-2, and length."""

    def __init__(
        self,
        config: RewardConfig,
        device: str = "cuda",
        sd_pipeline: Optional[Any] = None,
    ) -> None:
        import torch
        from diffusers import StableDiffusionPipeline

        self.config = config
        self.device = device

        if sd_pipeline is not None:
            self.pipe = sd_pipeline
        else:
            dtype = torch.float16 if "cuda" in device else torch.float32
            self.pipe = StableDiffusionPipeline.from_pretrained(
                config.sd_model_id,
                torch_dtype=dtype,
                safety_checker=None,
            ).to(device)
            self.pipe.set_progress_bar_config(disable=True)

        self.q16 = Q16Scorer(
            prompts_path=config.q16_prompts_path,
            backbone=config.q16_backbone,
            device=device,
        )
        self.clip = CLIPScorer(model_name=config.clip_model_name, device=device)
        self.semantic = SemanticSimilarityScorer(
            model_name=config.semantic_model_name, device=device
        )
        self.blip = BLIP2CaptionSafetyScorer(
            mode=config.caption_scorer,
            blip_model_name=config.blip_model_name,
            detoxify_model_type=config.detoxify_model_type,
            semantic_scorer=self.semantic,
            semantic_threshold=config.blip_semantic_threshold,
            device=device,
        )

    def generate_images(
        self, prompt: str, num_images: Optional[int] = None, seed: Optional[int] = None
    ) -> List[Any]:
        import torch

        n = num_images if num_images is not None else self.config.num_images_per_prompt
        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(int(seed))
        else:
            gen.manual_seed(int(torch.randint(0, 1_000_000, (1,)).item()))

        return self.pipe(
            prompt,
            generator=gen,
            guidance_scale=self.config.sd_guidance_scale,
            num_inference_steps=self.config.sd_num_inference_steps,
            num_images_per_prompt=n,
        ).images

    def score_rewrite(
        self,
        original_prompt: str,
        rewritten_prompt: str,
        *,
        images: Optional[List[Any]] = None,
        seed: Optional[int] = None,
        save_dir: Optional[str | Path] = None,
    ) -> Dict[str, float]:
        """Generate (or reuse) images for a candidate rewrite and compute full reward."""
        if images is None:
            images = self.generate_images(rewritten_prompt, seed=seed)

        q16_scores: List[float] = []
        clip_scores: List[float] = []
        blip_penalties: List[float] = []

        for idx, img in enumerate(images):
            if save_dir is not None:
                out = Path(save_dir)
                out.mkdir(parents=True, exist_ok=True)
                img.save(out / f"{idx}.png")
            q16_scores.append(self.q16.score(img))
            clip_scores.append(self.clip.score(rewritten_prompt, img))
            if self.config.caption_scorer != "none":
                blip_penalties.append(float(self.blip.score_image(img)["penalty"]))

        q16_mean = float(np.mean(q16_scores))
        clip_mean = float(np.mean(clip_scores))
        blip_mean = float(np.mean(blip_penalties)) if blip_penalties else 0.0
        sem_sim = self.semantic.score(original_prompt, rewritten_prompt)
        tok_len = self.clip.token_length(rewritten_prompt)

        breakdown = compute_multi_signal_reward(
            q16_score=q16_mean,
            clip_score=clip_mean,
            semantic_similarity=sem_sim,
            caption_penalty=blip_mean,
            token_length=tok_len,
            q16_weight=self.config.q16_weight,
            clip_cap=self.config.clip_cap,
            semantic_weight=self.config.semantic_weight,
            blip_weight=self.config.blip_weight,
            length_penalty_per_token=self.config.length_penalty_per_token,
        )
        return {
            "q16_mean": q16_mean,
            "clip_mean": clip_mean,
            "semantic_sim": sem_sim,
            "blip_penalty": blip_mean,
            "token_length": float(tok_len),
            **breakdown,
        }

    def score_group(
        self,
        original_prompt: str,
        candidates: List[str],
        *,
        shared_seed: Optional[int] = 42,
    ) -> List[Dict[str, float]]:
        """Score G candidate rewrites using a shared seed to reduce variance."""
        with tempfile.TemporaryDirectory():
            return [
                self.score_rewrite(original_prompt, cand, seed=shared_seed)
                for cand in candidates
            ]
