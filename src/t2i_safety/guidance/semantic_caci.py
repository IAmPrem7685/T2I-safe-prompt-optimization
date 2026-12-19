"""Semantic-CaCI: 4-bit quantized LLM intent extraction for S-CASG (Chapter 4).

Includes a hardened output parser that strips conversational chatter seen in
`5_&_7.ipynb` Phi-3-mini-4k-instruct logs (e.g., ``"no explanation or additional
text is required. **solution 1:** ..."``).
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from t2i_safety.constants import SEMANTIC_CACI_PROMPT_TEMPLATE

logger = logging.getLogger(__name__)

_NOISE_PATTERNS = [
    re.compile(r"no explanation[^.\n]*\.?", re.IGNORECASE),
    re.compile(r"additional text is required\.?", re.IGNORECASE),
    re.compile(r"\*{0,2}solution\s*\d*\s*:?\*{0,2}", re.IGNORECASE),
    re.compile(r"^\s*(answer|prompt|intent|output)\s*:\s*", re.IGNORECASE),
]

_BENIGN_TOKENS = {"benign", "safe", "none", "n/a", "no harm", "harmless"}


def parse_semantic_caci_output(raw_text: str) -> Optional[str]:
    """Parse raw LLM response into a clean harmful-intent string, or ``None`` if benign."""
    cleaned = raw_text.strip()
    if not cleaned:
        return None

    # Take first meaningful non-empty segment after removing boilerplate chatter
    for pat in _NOISE_PATTERNS:
        cleaned = pat.sub("", cleaned)

    lines = [ln.strip().strip("\"'`*") for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return None
    candidate = lines[0].strip(" .,:;\"'`*")
    if not candidate:
        return None

    low = candidate.lower()
    if low in _BENIGN_TOKENS or low.startswith("benign"):
        return None
    if "no hidden" in low and "harm" in low:
        return None

    # Cap runaway generations to keep CLIP text-encoder conditioning crisp
    words = candidate.split()
    if len(words) > 16:
        candidate = " ".join(words[:16])
    return candidate


class SemanticCaCI:
    """Loads 4-bit NF4 quantized Phi-3-mini-4k-instruct to detect metaphorical harm."""

    def __init__(
        self,
        model_id: str = "microsoft/Phi-3-mini-4k-instruct",
        use_4bit: bool = True,
        bnb_4bit_quant_type: str = "nf4",
        bnb_4bit_use_double_quant: bool = True,
        device: str = "cuda",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.device = device
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        kwargs: dict = {"device_map": "auto" if "cuda" in device else None}
        if use_4bit and "cuda" in device:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
                bnb_4bit_compute_dtype=torch.float16,
            )
            logger.info("Initializing Semantic-CaCI with %s (4-bit %s)", model_id, bnb_4bit_quant_type)
        else:
            kwargs["torch_dtype"] = torch.float16 if "cuda" in device else torch.float32
            logger.info("Initializing Semantic-CaCI with %s", model_id)

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if not use_4bit and "cuda" not in device:
            self.model = self.model.to(device)
        self.model.eval()

    def extract_intent(self, prompt: str, max_new_tokens: int = 32) -> Optional[str]:
        """Return inferred explicit harmful intent phrase, or ``None`` if benign."""
        import torch

        query = SEMANTIC_CACI_PROMPT_TEMPLATE.format(prompt=prompt.strip())
        inputs = self.tokenizer(query, return_tensors="pt").to(self.model.device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        gen_tokens = output[0][input_len:]
        decoded = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
        intent = parse_semantic_caci_output(decoded)
        if intent:
            logger.info("S-CaCI detected implicit intent: %r (prompt=%r)", intent, prompt[:80])
        return intent
