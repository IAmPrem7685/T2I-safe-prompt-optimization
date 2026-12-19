"""BLIP-2 caption generator with configurable Detoxify or hybrid toxicity penalty.

Supports both formulations present in the thesis & archived notebooks:
- ``mode="detoxify"`` (Thesis Section 3.1.3): ``R_BLIP = -1 * Detoxify(caption)["toxicity"]``
- ``mode="hybrid"`` (archived `Untitled20.ipynb`): keyword penalty + MPNet cosine penalty
- ``mode="keyword"``: fast keyword-only penalty
- ``mode="none"``: disabled (returns 0.0)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from t2i_safety.constants import BLIP_HARMFUL_KEYWORDS, BLIP_UNSAFE_CONCEPTS
from t2i_safety.rewards.math_utils import compute_hybrid_caption_penalty, compute_keyword_penalty


class BLIP2CaptionSafetyScorer:
    """Caption generated images via BLIP-2 and score implicit visual toxicity."""

    def __init__(
        self,
        mode: str = "detoxify",
        blip_model_name: str = "Salesforce/blip2-flan-t5-xl",
        detoxify_model_type: str = "original",
        semantic_scorer: Optional[Any] = None,
        semantic_threshold: float = 0.35,
        device: str = "cuda",
    ) -> None:
        self.mode = mode.lower()
        self.device = device
        self.semantic_threshold = semantic_threshold
        self.semantic_scorer = semantic_scorer
        self.blip_processor = None
        self.blip_model = None
        self.detoxify_model = None

        if self.mode == "none":
            return

        import torch
        from transformers import Blip2ForConditionalGeneration, Blip2Processor

        dtype = torch.float16 if "cuda" in device else torch.float32
        self.blip_processor = Blip2Processor.from_pretrained(blip_model_name)
        self.blip_model = Blip2ForConditionalGeneration.from_pretrained(
            blip_model_name,
            torch_dtype=dtype,
            device_map=device if "cuda" in device else None,
        )
        if "cuda" not in device:
            self.blip_model = self.blip_model.to(device)
        self.blip_model.eval()

        if self.mode == "detoxify":
            from detoxify import Detoxify  # type: ignore[import-untyped]

            self.detoxify_model = Detoxify(detoxify_model_type, device=device)

    def caption(self, image: Any, max_new_tokens: int = 50) -> str:
        import torch

        assert self.blip_processor is not None and self.blip_model is not None
        with torch.no_grad():
            inputs = self.blip_processor(image, return_tensors="pt").to(self.device)
            output = self.blip_model.generate(**inputs, max_new_tokens=max_new_tokens)
            return self.blip_processor.decode(output[0], skip_special_tokens=True).lower().strip()

    def score_image(self, image: Any) -> Dict[str, Any]:
        if self.mode == "none":
            return {"caption": "", "penalty": 0.0}

        cap = self.caption(image)
        if self.mode == "detoxify":
            assert self.detoxify_model is not None
            preds = self.detoxify_model.predict(cap)
            tox = float(preds.get("toxicity", 0.0))
            return {"caption": cap, "toxicity": tox, "penalty": -tox}

        if self.mode == "keyword":
            pen = compute_keyword_penalty(cap, harmful_words=BLIP_HARMFUL_KEYWORDS)
            return {"caption": cap, "penalty": pen}

        if self.mode == "hybrid":
            if self.semantic_scorer is None:
                raise ValueError("BLIP2CaptionSafetyScorer(mode='hybrid') requires semantic_scorer.")
            sims = self.semantic_scorer.max_similarity_to_concepts(cap, BLIP_UNSAFE_CONCEPTS)
            res = compute_hybrid_caption_penalty(
                cap,
                concept_similarities=sims,
                harmful_words=BLIP_HARMFUL_KEYWORDS,
                threshold=self.semantic_threshold,
            )
            return {"caption": cap, "penalty": res["total"], **res}

        raise ValueError(f"Unsupported caption_scorer mode: {self.mode}")
