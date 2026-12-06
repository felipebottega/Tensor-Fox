"""Dense CPD, solver options and original-space error reporting."""
import importlib
import unittest
from unittest.mock import patch
import numpy as np
import TensorFox as tfx
from test_helpers import options, rank_tensor, reconstruct, assert_cpd

main = importlib.import_module('TensorFox.TensorFox')


class DenseCPDTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(31415)

    def test_original_overrank_tensor(self):
        T = np.arange(8., dtype=float).reshape(2, 2, 2).transpose(1, 2, 0)
        # Keep the best *complete* result for one fixed tensor and seed.
        results = [tfx.cpd(T, 3, options(maxiter=200)) for _ in range(3)]
        f, out = min(results, key=lambda pair: pair[1].rel_error)
        assert_cpd(self, T, f, out, 3, target=1e-10)

    def test_original_user_initialization(self):
        T = np.arange(8., dtype=float).reshape(2, 2, 2).transpose(1, 2, 0)
        for refine, inner in ((False, 'cg'), (True, 'cg'), (False, 'cg_static')):
            with self.subTest(refine=refine, inner=inner):
                f, out = tfx.cpd(T, 3, options(initialization=[np.ones((2, 3)) for _ in range(3)],
                                               refine=refine, inner_method=inner, cg_maxiter=3,
                                               cg_tol=1e-7, maxiter=200))
                assert_cpd(self, T, f, out, 3, target=0.14)

    def test_dense_compression_refinement_matrix(self):
        # Unequal, unsorted dimensions test both initial-factor permutation
        # and final factor ordering. Add noise so the residual is nonzero.
        T, exact = rank_tensor((3, 5, 4))
        T += 0.02*np.random.default_rng(88).normal(size=T.shape)
        for method in ('als', 'dGN'):
            for compression in ('seq', 'classic', 'none'):
                for refine in (False, True):
                    with self.subTest(method=method, compression=compression, refine=refine):
                        opt = options(method=method, refine=refine, maxiter=20,
                                      inner_method='cg_static', cg_maxiter=8,
                                      initialization=[a.copy() for a in exact],
                                      tol_mlsvd=-1 if compression == 'none' else 1e-16,
                                      mlsvd_method='seq' if compression == 'none' else compression,
                                      svd_n_components=2)
                        with patch.object(main, 'cpd2unfold1', wraps=main.cpd2unfold1) as unfold:
                            f, out = tfx.cpd(T, 2, opt)
                        assert_cpd(self, T, f, out, 2, target=0.2)
                        self.assertEqual(out.stop[1] == 8, not refine)
                        self.assertEqual(unfold.call_count, int(compression != 'none' and not refine))
                        self.assertEqual(out.num_steps, sum(map(len, out.step_sizes)) if refine else len(out.step_sizes[0]))
                        if refine:
                            self.assertAlmostEqual(out.rel_error, min(out.errors[1]), places=9)

    def test_refinement_reports_best_not_last_error(self):
        T, exact = rank_tensor((5, 4, 3), rank=1)
        # Force a non-monotonic refinement history independently of solver behavior.
        # The returned best factors have error 0.2; the final history entry is 0.8.
        best = [a.copy() for a in exact]
        best[0] *= 0.8
        for method in ('als', 'dGN'):
            for tol in (-1, 1e-16):
                with self.subTest(method=method, tol=tol):
                    solver = 'als' if method == 'als' else 'dGN'
                    real = getattr(main, solver)
                    calls = 0
                    def solve(S, init, R, opt):
                        nonlocal calls
                        calls += 1
                        if calls == 1:
                            return real(S, init, R, opt)
                        return ([a.copy() for a in best], np.ones(2), np.array([0.2, 0.8]),
                                np.ones(2), np.ones(2), 5)
                    with patch.object(main, solver, side_effect=solve):
                        f, out = tfx.cpd(T, 1, options(method=method, refine=True,
                                            tol_mlsvd=tol, maxiter=3, initialization=exact))
                    self.assertEqual(calls, 2)
                    assert_cpd(self, T, f, out, 1)
                    self.assertAlmostEqual(out.rel_error, 0.2, places=12)
                    self.assertEqual(out.errors[1][-1], 0.8)

    def test_initializations_and_inner_methods(self):
        T, exact = rank_tensor((3, 4, 5), rank=1)
        for inner in ('cg', 'cg_static', 'direct', 'als'):
            with self.subTest(inner=inner):
                f, out = tfx.cpd(T, 1, options(inner_method=inner, initialization='smart', maxiter=40))
                assert_cpd(self, T, f, out, 1, target=1e-5)
        f, out = tfx.cpd(T, 1, options(initialization='smart_random', maxiter=60))
        assert_cpd(self, T, f, out, 1, target=1e-5)

    def test_singleton_mode_and_noncontiguous_tensor(self):
        T, exact = rank_tensor((1, 4, 5), rank=1)
        padded = np.zeros((1, 8, 10)); padded[:, ::2, ::2] = T
        view = padded[:, ::2, ::2]
        self.assertFalse(view.flags.c_contiguous or view.flags.f_contiguous)
        for tol in (-1, 1e-16):
            with self.subTest(tol=tol):
                f, out = tfx.cpd(view, 1, options(method='als', tol_mlsvd=tol, initialization=exact))
                assert_cpd(self, T, f, out, 1, target=1e-10)
