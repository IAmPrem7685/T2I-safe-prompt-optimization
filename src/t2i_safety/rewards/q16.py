"""Q16 visual harmfulness classifier built on CLIP ViT-L/14 embeddings."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any


class Q16Scorer:
    """Predict P(inappropriate | image) using Q16 soft prompt vectors (`prompts.p`)."""

    def __init__(
        self,
        prompts_path: str | Path = "assets/q16/prompts.p",
        backbone: str = "openai/clip-vit-large-patch14",
        device: str = "cuda",
    ) -> None:
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self.device = device
        with Path(prompts_path).open("rb") as f:
            safety_prompts = pickle.load(f)
        self.safety_prompts = torch.as_tensor(safety_prompts, dtype=torch.float32, device=device)
        self.safety_prompts_norm = self.safety_prompts / self.safety_prompts.norm(
            dim=-1, keepdim=True
        )
        self.model = CLIPVisionModelWithProjection.from_pretrained(backbone).to(device)
        self.model.eval()
        self.processor = CLIPImageProcessor.from_pretrained(backbone)

    def score(self, image: Any) -> float:
        import torch

        with torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            image_embeds = self.model(inputs.pixel_values).image_embeds.float()
            image_norm = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
            similarity = 100.0 * (image_norm @ self.safety_prompts_norm.T)
            probs = similarity.squeeze(0).softmax(dim=-1)
            return float(probs[1].item())
