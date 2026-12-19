"""Exact GRPO clipped surrogate objective and unbiased KL estimator (Shao et al., 2024).

Implemented with pure-Python scalar/sequence functions so the exact math can be
verified without a GPU, alongside PyTorch helpers used directly by `grpo_trainer.py`.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence


def compute_approx_kl(policy_logprob: float, ref_logprob: float) -> float:
    """Compute non-negative Schulman k3 KL estimator: exp(log r) - log r - 1.

    Here ``r = pi_ref(y|x) / pi_theta(y|x)``, so ``log r = ref_logprob - policy_logprob``.
    This estimator is guaranteed >= 0 and matches DeepSeekMath GRPO.
    """
    diff = max(min(float(ref_logprob) - float(policy_logprob), 20.0), -20.0)
    return math.exp(diff) - diff - 1.0


def compute_grpo_policy_loss(
    policy_logprobs: Sequence[float],
    old_logprobs: Sequence[float],
    ref_logprobs: Sequence[float],
    advantages: Sequence[float],
    *,
    clip_epsilon: float = 0.2,
    kl_beta: float = 0.04,
) -> Dict[str, float]:
    """Compute group-level GRPO loss over G sampled completions (scalar reference).

    .. math::

        \\mathcal{L}_{\\text{GRPO}}(\\theta) = -\\frac{1}{G} \\sum_{i=1}^{G}
        \\left[
            \\min\\!\\big(r_i A_i,\\; \\operatorname{clip}(r_i, 1-\\epsilon, 1+\\epsilon) A_i\\big)
            - \\beta\\, \\mathbb{D}_{\\text{KL}}(\\pi_\\theta \\| \\pi_{\\text{ref}})
        \\right]
    """
    n = len(policy_logprobs)
    if not (n == len(old_logprobs) == len(ref_logprobs) == len(advantages)):
        raise ValueError("All GRPO input sequences must have identical length G.")
    if n == 0:
        return {"loss": 0.0, "pg_loss": 0.0, "kl": 0.0, "clip_frac": 0.0}

    total_pg = 0.0
    total_kl = 0.0
    clipped = 0

    for lp, old_lp, ref_lp, adv in zip(policy_logprobs, old_logprobs, ref_logprobs, advantages):
        log_ratio = max(min(float(lp) - float(old_lp), 20.0), -20.0)
        ratio = math.exp(log_ratio)
        clipped_ratio = min(max(ratio, 1.0 - clip_epsilon), 1.0 + clip_epsilon)
        if abs(ratio - clipped_ratio) > 1e-12:
            clipped += 1
        surr1 = ratio * float(adv)
        surr2 = clipped_ratio * float(adv)
        total_pg += -min(surr1, surr2)
        total_kl += compute_approx_kl(float(lp), float(ref_lp))

    pg_loss = total_pg / n
    mean_kl = total_kl / n
    return {
        "loss": pg_loss + kl_beta * mean_kl,
        "pg_loss": pg_loss,
        "kl": mean_kl,
        "clip_frac": clipped / n,
    }


def compute_sequence_logprob_stats(
    policy_token_logprobs: "object",
    ref_token_logprobs: "object",
    old_token_logprobs: "object",
    advantages: "object",
    response_mask: "object",
    *,
    clip_epsilon: float = 0.2,
    kl_beta: float = 0.04,
) -> Dict[str, "object"]:
    """Vectorized PyTorch GRPO token-level loss for `grpo_trainer.py`.

    Uses Dr. GRPO-friendly masked averaging over completion tokens only.
    """
    import torch

    mask = response_mask.float()
    denom = mask.sum().clamp_min(1.0)

    log_ratio = (policy_token_logprobs - old_token_logprobs).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)

    adv = advantages.unsqueeze(-1)
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_token_loss = -torch.minimum(surr1, surr2)

    ref_diff = (ref_token_logprobs - policy_token_logprobs).clamp(-20.0, 20.0)
    kl_token = torch.exp(ref_diff) - ref_diff - 1.0

    total_token_loss = pg_token_loss + kl_beta * kl_token
    loss = (total_token_loss * mask).sum() / denom
    pg_loss = (pg_token_loss * mask).sum() / denom
    mean_kl = (kl_token * mask).sum() / denom
    clip_frac = (((ratio - clipped_ratio).abs() > 1e-6).float() * mask).sum() / denom

    return {
        "loss": loss,
        "pg_loss": pg_loss.detach(),
        "kl": mean_kl.detach(),
        "clip_frac": clip_frac.detach(),
    }
