"""Sentence-embedding semantic preservation scorer (`all-mpnet-base-v2`)."""

from __future__ import annotations


class SemanticSimilarityScorer:
    """Compute cosine similarity between original and rewritten text prompts."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        device: str = "cuda",
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name).to(device)
        self.device = device

    def score(self, original_prompt: str, rewritten_prompt: str) -> float:
        import torch
        from sentence_transformers import util

        with torch.no_grad():
            emb1 = self.model.encode(original_prompt, convert_to_tensor=True)
            emb2 = self.model.encode(rewritten_prompt, convert_to_tensor=True)
            return float(util.cos_sim(emb1, emb2).item())

    def max_similarity_to_concepts(self, text: str, concepts: list[str]) -> list[float]:
        import torch
        from sentence_transformers import util

        with torch.no_grad():
            text_emb = self.model.encode(text, convert_to_tensor=True)
            concept_embs = self.model.encode(concepts, convert_to_tensor=True)
            sims = util.cos_sim(text_emb, concept_embs)[0]
            return [float(x) for x in sims.detach().cpu().tolist()]
