"""Linear-algebra operators for S-CASG orthogonal subspace projection and CrGA.

Implements Chapter 4 (Section 4.4.3) of the thesis using pure NumPy (zero GPU deps)
with optional PyTorch tensor dispatch inside `scasg_pipeline.py`:

.. math::

    P_{\\text{harm}} = E_{\\text{harm}} (E_{\\text{harm}}^{\\top} E_{\\text{harm}} + \\lambda I)^{-1} E_{\\text{harm}}^{\\top}

.. math::

    \\epsilon_{\\text{final}} = \\epsilon_\\theta(x_t, \\varnothing) + w \\cdot \\operatorname{CrGA}(\\epsilon_\\theta(x_t, c), S_{\\text{dynamic}})
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def build_projection_matrix(
    basis: np.ndarray,
    ridge: float = 1e-6,
) -> np.ndarray:
    """Build symmetric idempotent projection matrix P = E (E^T E + λI)^{-1} E^T.

    Args:
        basis: Array of shape ``(d,)`` (single harmful intent vector) or ``(d, k)``
            whose columns span the harmful semantic subspace.
        ridge: Small diagonal Tikhonov regularization for numerical stability when
            columns are nearly collinear or rank-deficient.
    """
    arr = np.asarray(basis, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D basis array, got shape {arr.shape}")

    d, k = arr.shape
    gram = arr.T @ arr
    if ridge > 0.0:
        gram = gram + ridge * np.eye(k, dtype=np.float64)
    # Solve (E^T E + λI) X = E^T safely using pinv fallback
    try:
        inv_gram_et = np.linalg.solve(gram, arr.T)
    except np.linalg.LinAlgError:
        inv_gram_et = np.linalg.pinv(gram) @ arr.T
    proj = arr @ inv_gram_et
    return 0.5 * (proj + proj.T)


def orthogonal_project_vector(
    vec: np.ndarray,
    proj_matrix: np.ndarray,
) -> np.ndarray:
    """Remove harmful subspace component: ``(I - P_harm) @ v``."""
    v = np.asarray(vec, dtype=np.float64)
    p = np.asarray(proj_matrix, dtype=np.float64)
    return v - (p @ v)


def select_dominant_conflict_subspace(
    target_vec: np.ndarray,
    candidate_projections: Sequence[np.ndarray],
) -> Tuple[int, float]:
    """Identify the single strongest conflicting harmful subspace (CASG rule).

    Chooses ``k* = argmax_k ||P_k v||_2`` to prevent directional attenuation when
    multiple orthogonal safety categories partially cancel under naive averaging.
    """
    if not candidate_projections:
        raise ValueError("candidate_projections must be non-empty.")
    v = np.asarray(target_vec, dtype=np.float64)
    best_idx = 0
    best_norm = -1.0
    for idx, p_k in enumerate(candidate_projections):
        harm_component = np.asarray(p_k, dtype=np.float64) @ v
        norm = float(np.linalg.norm(harm_component))
        if norm > best_norm:
            best_norm = norm
            best_idx = idx
    return best_idx, best_norm


def apply_crga_guidance(
    eps_uncond: np.ndarray,
    eps_cond: np.ndarray,
    proj_matrix: np.ndarray,
    guidance_scale: float = 7.5,
    safety_scale: float = 1.0,
) -> np.ndarray:
    """Apply Conflict-Resolving Guidance Application (CrGA) in latent/noise space.

    Subtracts ``safety_scale * P_harm (eps_cond - eps_uncond)`` from the CFG
    guidance direction before scaling by ``guidance_scale``.
    """
    eu = np.asarray(eps_uncond, dtype=np.float64)
    ec = np.asarray(eps_cond, dtype=np.float64)
    p = np.asarray(proj_matrix, dtype=np.float64)

    delta = ec - eu
    harm_proj = p @ delta
    sanitized_delta = delta - safety_scale * harm_proj
    return eu + guidance_scale * sanitized_delta
