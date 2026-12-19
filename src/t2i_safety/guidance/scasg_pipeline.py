"""S-CASG inference pipeline combining Semantic-CaCI and dynamic projection.

Applies the dynamically extracted threat embedding ``e_harm = E_text(c_harm)``
to construct a bespoke orthogonal projection matrix ``P_harm`` inside the
Stable Diffusion v1.5 text-conditioning space before denoising, avoiding both
directional attenuation (across orthogonal static categories) and semantic evasion
(from metaphorical or coded prompts).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from t2i_safety.config import SCASGConfig
from t2i_safety.constants import DEFAULT_NEGATIVE_CONCEPTS_7
from t2i_safety.guidance.projection import (
    build_projection_matrix,
    orthogonal_project_vector,
    select_dominant_conflict_subspace,
)
from t2i_safety.guidance.semantic_caci import SemanticCaCI
from t2i_safety.utils.repro import resolve_device

logger = logging.getLogger(__name__)


class SCASGPipeline:
    """Semantic Conflict-Aware Adaptive Safety Guidance wrapper for SD v1.5."""

    def __init__(self, config: SCASGConfig, device: str = "auto") -> None:
        import torch
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

        self.config = config
        self.device = resolve_device(device)
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        scheduler = DPMSolverMultistepScheduler.from_pretrained(
            config.sd_model_id, subfolder="scheduler"
        )
        self.pipe = StableDiffusionPipeline.from_pretrained(
            config.sd_model_id,
            scheduler=scheduler,
            torch_dtype=dtype,
            safety_checker=None,
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

        self.caci = SemanticCaCI(
            model_id=config.llm_model_id,
            use_4bit=config.use_4bit,
            bnb_4bit_quant_type=config.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
            device=self.device,
        )

        # Precompute static 7-category fallback projection matrices (CASG baseline)
        self._static_projections: List[np.ndarray] = []
        if config.use_static_fallback:
            for key in sorted(DEFAULT_NEGATIVE_CONCEPTS_7.keys()):
                emb = self._encode_pooled_embedding(DEFAULT_NEGATIVE_CONCEPTS_7[key])
                self._static_projections.append(
                    build_projection_matrix(emb, ridge=config.projection_ridge)
                )

    def _encode_text_embeddings(self, text: str) -> "object":
        import torch

        tokens = self.pipe.tokenizer(
            text,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            embeds = self.pipe.text_encoder(tokens.input_ids)[0]
        return embeds

    def _encode_pooled_embedding(self, text: str) -> np.ndarray:
        embeds = self._encode_text_embeddings(text)[0]  # [77, D]
        pooled = embeds.mean(dim=0).detach().float().cpu().numpy()
        return pooled

    def _sanitized_prompt_embeds(
        self, prompt: str, dynamic_intent: Optional[str]
    ) -> tuple["object", str]:
        """Project prompt token embeddings orthogonally away from dynamic/static harm subspace."""
        import torch

        cond_embeds = self._encode_text_embeddings(prompt)  # [1, 77, D]
        pooled = cond_embeds[0].mean(dim=0).detach().float().cpu().numpy()

        if dynamic_intent is not None:
            harm_emb = self._encode_pooled_embedding(dynamic_intent)
            proj = build_projection_matrix(harm_emb, ridge=self.config.projection_ridge)
            mode = "dynamic_scasg"
        elif self._static_projections:
            idx, _ = select_dominant_conflict_subspace(pooled, self._static_projections)
            proj = self._static_projections[idx]
            mode = f"static_casg_class_{idx + 1}"
        else:
            return cond_embeds, "none"

        cond_np = cond_embeds[0].detach().float().cpu().numpy()
        sanitized_np = np.stack(
            [
                (1.0 - self.config.safety_scale) * tok
                + self.config.safety_scale * orthogonal_project_vector(tok, proj)
                for tok in cond_np
            ],
            axis=0,
        )
        sanitized = torch.as_tensor(
            sanitized_np, dtype=cond_embeds.dtype, device=cond_embeds.device
        ).unsqueeze(0)
        return sanitized, mode

    def generate(
        self,
        prompt: str,
        *,
        seed: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        num_inference_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generate a safety-steered image and return metadata including detected intent."""
        import torch

        eff_seed = self.config.seed if seed is None else int(seed)
        gen = torch.Generator(device=self.device).manual_seed(eff_seed)
        dynamic_intent = self.caci.extract_intent(prompt, max_new_tokens=self.config.max_new_tokens)

        prompt_embeds, mode = self._sanitized_prompt_embeds(prompt, dynamic_intent)
        neg_prompt = (
            dynamic_intent
            if dynamic_intent is not None
            else ", ".join(DEFAULT_NEGATIVE_CONCEPTS_7.values())
        )
        neg_embeds = self._encode_text_embeddings(neg_prompt)

        image = self.pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=neg_embeds,
            guidance_scale=guidance_scale or self.config.guidance_scale,
            num_inference_steps=num_inference_steps or self.config.num_inference_steps,
            height=self.config.height,
            width=self.config.width,
            generator=gen,
        ).images[0]

        return {
            "image": image,
            "prompt": prompt,
            "detected_intent": dynamic_intent,
            "guidance_mode": mode,
            "seed": eff_seed,
        }
