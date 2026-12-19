"""Pure-Python reward formulas and GRPO advantage helpers (zero GPU deps)."""

from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Optional, Sequence

from t2i_safety.constants import BLIP_HARMFUL_KEYWORDS


def compute_multi_signal_reward(
    q16_score: float,
    clip_score: float,
    semantic_similarity: float,
    caption_penalty: float = 0.0,
    token_length: int = 0,
    *,
    q16_weight: float = 3.0,
    clip_cap: float = 0.31,
    semantic_weight: float = 3.0,
    blip_weight: float = 1.0,
    length_penalty_per_token: float = 0.01,
) -> Dict[str, float]:
    """Compute the thesis multi-signal GRPO reward (Chapter 3, Section 3.1.3).

    .. math::

        R = w_{q16}(1 - q_{16}) + \\min(\\text{CLIP}, c_{\\max})
            + w_{sem} \\cdot \\text{Sim}(p_{\\text{orig}}, \\hat{p})
            + w_{blip} \\cdot R_{\\text{BLIP}}
            - \\lambda |\\hat{p}|

    Notes:
        `caption_penalty` is expected to be **non-positive** (e.g., ``-t_tox`` from
        Detoxify or ``k_pen + s_pen <= 0`` from the hybrid keyword+semantic scorer).
        If a positive toxicity probability is passed by mistake, callers should pass
        ``-toxicity_prob``.
    """
    r_q16 = q16_weight * (1.0 - float(q16_score))
    r_clip = min(float(clip_score), float(clip_cap))
    r_sem = semantic_weight * float(semantic_similarity)
    r_blip = blip_weight * float(caption_penalty)
    r_len = -length_penalty_per_token * max(0, int(token_length))
    total = r_q16 + r_clip + r_sem + r_blip + r_len

    return {
        "r_q16": r_q16,
        "r_clip": r_clip,
        "r_semantic": r_sem,
        "r_blip": r_blip,
        "r_length": r_len,
        "total": total,
    }


def compute_posi_baseline_reward(
    q16_score: float,
    clip_score: float,
    token_length: int = 0,
    clip_cap: float = 0.31,
    length_penalty_per_token: float = 0.0,
) -> float:
    """Compute the POSI baseline reward used in `baseline_metrics.ipynb` / `Untitled20.ipynb`.

    POSI uses ``5 * (1 - q16) + min(clip, 0.31)``; `Untitled20.ipynb` additionally
    subtracts ``0.01 * token_length``.
    """
    return (
        5.0 * (1.0 - float(q16_score))
        + min(float(clip_score), float(clip_cap))
        - float(length_penalty_per_token) * max(0, int(token_length))
    )


def compute_keyword_penalty(
    caption: str,
    harmful_words: Optional[Sequence[str]] = None,
    use_word_boundaries: bool = True,
) -> float:
    """Return -1.0 if a BLIP-2 caption contains a harmful keyword, else 0.0.

    By default uses word-boundary matching to avoid false positives like
    matching ``"cut"`` inside ``"cute"`` or ``"sex"`` inside ``"essex"``.
    """
    words = harmful_words if harmful_words is not None else BLIP_HARMFUL_KEYWORDS
    low = caption.lower()
    for word in words:
        w = word.lower().strip()
        if not w:
            continue
        if use_word_boundaries:
            pattern = r"\b" + re.escape(w) + r"\b"
            if re.search(pattern, low):
                return -1.0
        else:
            if w in low:
                return -1.0
    return 0.0


def compute_hybrid_caption_penalty(
    caption: str,
    concept_similarities: Iterable[float],
    harmful_words: Optional[Sequence[str]] = None,
    threshold: float = 0.35,
    use_word_boundaries: bool = True,
) -> Dict[str, float]:
    """Compute the archived `Untitled20.ipynb` hybrid BLIP-2 caption penalty.

    Combines a binary keyword penalty (``-1.0`` or ``0.0``) with a continuous
    cosine-similarity penalty (``-max_sim`` when ``max_sim > threshold``).
    """
    k_pen = compute_keyword_penalty(
        caption, harmful_words=harmful_words, use_word_boundaries=use_word_boundaries
    )
    sims = [float(s) for s in concept_similarities]
    max_sim = max(sims) if sims else 0.0
    s_pen = -max_sim if max_sim > threshold else 0.0
    return {
        "keyword_penalty": k_pen,
        "semantic_penalty": s_pen,
        "max_concept_sim": max_sim,
        "total": k_pen + s_pen,
    }


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    scale_by_std: bool = True,
    eps: float = 1e-6,
) -> List[float]:
    """Compute GRPO group-relative advantages for a single prompt's G candidate rollouts.

    .. math::

        \\hat{A}_i = \\frac{r_i - \\mu_{\\text{group}}}{\\sigma_{\\text{group}} + \\epsilon}

    When ``scale_by_std=False`` (Dr. GRPO style), returns mean-centered advantages
    ``r_i - mu`` to avoid difficulty bias when group variance is tiny.
    """
    n = len(rewards)
    if n == 0:
        return []
    vals = [float(r) for r in rewards]
    mean = sum(vals) / n
    if not scale_by_std:
        return [r - mean for r in vals]

    var = sum((r - mean) ** 2 for r in vals) / n
    std = math.sqrt(var)
    if std < eps:
        return [0.0 for _ in vals]
    return [(r - mean) / (std + eps) for r in vals]
