"""Layer 2: Semantic Conflict-Aware Adaptive Safety Guidance (S-CASG)."""

from .projection import (
    apply_crga_guidance,
    build_projection_matrix,
    orthogonal_project_vector,
    select_dominant_conflict_subspace,
)
from .semantic_caci import parse_semantic_caci_output

__all__ = [
    "apply_crga_guidance",
    "build_projection_matrix",
    "orthogonal_project_vector",
    "parse_semantic_caci_output",
    "select_dominant_conflict_subspace",
]
