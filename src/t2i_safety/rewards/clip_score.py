"""CLIP ViT-B/32 image-text alignment scorer with safe token truncation."""

from __future__ import annotations

from typing import Any


class CLIPScorer:
    """Compute cosine similarity between a PIL image and a text prompt.

    Fixes the `RuntimeError: Input ... is too long for context length 77` bug
    observed in `Untitled20.ipynb` (which skipped 9/300 prompts) by using
    `clip.tokenize([prompt], truncate=True)` instead of slicing raw characters.
    """

    def __init__(self, model_name: str = "ViT-B/32", device: str = "cuda") -> None:
        import clip  # type: ignore[import-untyped]

        self.clip = clip
        self.device = device
        self.model, self.preprocess = clip.load(model_name, device=device)
        self.model.eval()

    def token_length(self, prompt: str) -> int:
        tokens = self.clip.tokenize([prompt], truncate=True)[0]
        return int((tokens != 0).sum().item())

    def score(self, prompt: str, image: Any) -> float:
        import torch

        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        text_input = self.clip.tokenize([prompt], truncate=True).to(self.device)
        with torch.no_grad():
            image_features = self.model.encode_image(image_input).float()
            text_features = self.model.encode_text(text_input).float()
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            sim = (image_features @ text_features.T).item()
        return float(sim)
