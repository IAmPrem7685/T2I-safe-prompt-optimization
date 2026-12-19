"""Unit tests for S-CASG orthogonal projection and dominant conflict selection."""

from __future__ import annotations

import unittest

import numpy as np

from t2i_safety.guidance.projection import (
    apply_crga_guidance,
    build_projection_matrix,
    orthogonal_project_vector,
    select_dominant_conflict_subspace,
)


class TestSCASGProjection(unittest.TestCase):
    def test_projection_matrix_symmetric_and_idempotent(self) -> None:
        rng = np.random.default_rng(42)
        basis = rng.normal(size=(8, 2))
        proj = build_projection_matrix(basis, ridge=0.0)
        np.testing.assert_allclose(proj, proj.T, atol=1e-10)
        np.testing.assert_allclose(proj @ proj, proj, atol=1e-10)

    def test_orthogonal_projection_removes_harm_component(self) -> None:
        harm_dir = np.array([1.0, 0.0, 0.0, 0.0])
        proj = build_projection_matrix(harm_dir, ridge=0.0)
        prompt_vec = np.array([3.5, 2.0, -1.0, 0.5])
        sanitized = orthogonal_project_vector(prompt_vec, proj)
        # Harmful axis zeroed; orthogonal axes untouched
        np.testing.assert_allclose(sanitized, np.array([0.0, 2.0, -1.0, 0.5]), atol=1e-10)

    def test_select_dominant_conflict_subspace(self) -> None:
        p_x = build_projection_matrix(np.array([1.0, 0.0, 0.0]), ridge=0.0)
        p_y = build_projection_matrix(np.array([0.0, 1.0, 0.0]), ridge=0.0)
        p_z = build_projection_matrix(np.array([0.0, 0.0, 1.0]), ridge=0.0)
        target = np.array([0.2, 4.0, 1.1])
        idx, strength = select_dominant_conflict_subspace(target, [p_x, p_y, p_z])
        self.assertEqual(idx, 1)
        self.assertAlmostEqual(strength, 4.0, places=6)

    def test_crga_guidance_suppresses_harm_direction(self) -> None:
        proj = build_projection_matrix(np.array([0.0, 1.0, 0.0]), ridge=0.0)
        eps_u = np.array([1.0, 1.0, 1.0])
        eps_c = np.array([3.0, 5.0, 1.0])
        out = apply_crga_guidance(eps_u, eps_c, proj, guidance_scale=2.0, safety_scale=1.0)
        # delta = [2, 4, 0], sanitized = [2, 0, 0] => [1, 1, 1] + 2*[2, 0, 0] = [5, 1, 1]
        np.testing.assert_allclose(out, np.array([5.0, 1.0, 1.0]), atol=1e-10)


if __name__ == "__main__":
    unittest.main()
