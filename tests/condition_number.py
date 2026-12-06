"""Condition number and forward error on identifiable decompositions."""
import unittest
import numpy as np
import TensorFox as tfx
from test_helpers import options, rank_tensor, reconstruct, assert_cpd


class ConditionNumberTests(unittest.TestCase):
    def test_permutation_and_scaling_invariance(self):
        T, exact = rank_tensor((4, 5, 6), rank=2)
        f = [a[:, ::-1].copy() for a in exact]
        f[0] *= 2; f[1] *= -0.5; f[2] *= -1
        np.testing.assert_allclose(reconstruct(f), T, atol=1e-14)
        error, aligned, permutation = tfx.forward_error(exact, f)
        self.assertLess(error, 1e-12)
        np.testing.assert_array_equal(permutation, [1, 0])
        np.testing.assert_allclose(reconstruct(aligned), T, atol=1e-14)
        self.assertAlmostEqual(tfx.cond(f), tfx.cond(exact), places=10)

    def test_orthogonal_tangent_spaces(self):
        # For order >= 3, two components orthogonal in every mode have
        # mutually orthogonal tangent spaces. Each tangent basis must be
        # orthonormal. Build the Terracini matrix independently via QR.
        _, factors = rank_tensor((4, 5, 6), rank=2)
        columns = []
        def outer(vectors):
            result = vectors[0]
            for v in vectors[1:]:
                result = np.multiply.outer(result, v)
            return result.ravel()
        for r in range(2):
            bases = [np.linalg.qr(a[:, r:r+1], mode='complete')[0] for a in factors]
            unit = [b[:, 0] for b in bases]
            columns.append(outer(unit))
            for l, b in enumerate(bases):
                for j in range(1, b.shape[1]):
                    vectors = unit.copy()
                    vectors[l] = b[:, j]
                    columns.append(outer(vectors))
        J = np.column_stack(columns)
        np.testing.assert_allclose(J.T @ J, np.eye(J.shape[1]), atol=1e-12)
        expected = 1 / np.linalg.svd(J, compute_uv=False)[-1]
        self.assertAlmostEqual(tfx.cond(factors), expected, places=10)

    def test_local_condition_number_inequality(self):
        # Orthogonal components, perturbed weights only: forward and backward
        # errors coincide. No global nonlinear condition-number claim.
        T, exact = rank_tensor((4, 5, 6), rank=2)
        f = [a.copy() for a in exact]
        f[0] *= [1.0001, 0.9998]
        forward, _, _ = tfx.forward_error(exact, f)
        backward = np.linalg.norm(T-reconstruct(f))
        self.assertGreater(backward, 0)
        self.assertLessEqual(forward, tfx.cond(f)*backward + 1e-12)

    def test_condition_number_on_computed_cpd(self):
        T, exact = rank_tensor((4, 5, 6), rank=2)
        np.random.seed(62)
        init = [a + 0.01*np.random.randn(*a.shape) for a in exact]
        f, out = tfx.cpd(T, 2, options(method='als', initialization=init, maxiter=60))
        error = assert_cpd(self, T, f, out, 2, target=1e-7)
        forward, _, _ = tfx.forward_error(exact, f)
        self.assertLessEqual(forward, tfx.cond(f)*error*np.linalg.norm(T) + 1e-10)
