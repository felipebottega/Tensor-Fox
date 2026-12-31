"""Regression tests for numerical kernels, validation and recent corrections."""
import importlib
import tempfile
from pathlib import Path
from types import SimpleNamespace
from test_helpers import order_progress
import unittest
from unittest.mock import patch
import numpy as np
import TensorFox as tfx
import TensorFox.Auxiliar as aux
import TensorFox.Compression as cmpr
import TensorFox.Conversion as cnv
import TensorFox.MultilinearAlgebra as ml
from test_helpers import options, mapped, rank_tensor, reconstruct, sparse_fixture

als_module = importlib.import_module('TensorFox.Alternating_Least_Squares')


class NumericalTests(unittest.TestCase):
    def test_blocked_cpd_error_mixed_dtypes_layouts_and_orders(self):
        rng = np.random.default_rng(523)
        for dims in ((3, 4, 5), (1, 3, 4), (2, 3, 2, 4), (2,)*12):
            with order_progress(self, len(dims)):
                for tensor_dtype, factor_dtype in ((np.float32, np.float64), (np.float64, np.float32),
                                                    (np.float64, np.float64), (np.float32, np.float32)):
                    with self.subTest(dims=dims, tensor=tensor_dtype, factors=factor_dtype):
                        T = rng.normal(size=dims).astype(tensor_dtype)
                        f = [rng.normal(size=(n, 2)).astype(factor_dtype) for n in dims]
                        expected = np.linalg.norm(T.astype(np.float64)-reconstruct(f))
                        rtol = 3e-6 if factor_dtype == np.float32 else 1e-12
                        for order in ('C', 'F'):
                            unfolding = np.array(T.reshape(dims[0], -1, order='F'), order=order)
                            for budget in (1, 257, None):
                                np.testing.assert_allclose(cnv.cpd_error(unfolding, f, block_bytes=budget), expected, rtol=rtol)
                            np.testing.assert_allclose(cnv.dense_cpd_error(np.array(T, order=order), f), expected, rtol=rtol)
        T = rng.normal(size=(6, 4, 8))[::2, :, ::2]
        f = [rng.normal(size=(n, 2)) for n in T.shape]
        np.testing.assert_allclose(cnv.dense_cpd_error(T, f), np.linalg.norm(T-reconstruct(f)), rtol=1e-12)

    def test_foldback_every_mode_and_order(self):
        for L in range(3, 13):
            with order_progress(self, L):
                dims = (2, 3) + (2,)*(L-2)
                T = np.arange(np.prod(dims), dtype=float).reshape(dims)
                for mode in range(1, L+1):
                    with self.subTest(order=L, mode=mode):
                        expected = np.moveaxis(T, mode-1, 0).reshape(dims[mode-1], -1, order='F')
                        np.testing.assert_array_equal(cnv.foldback(expected, dims, mode), T)
                        if L in (3, 4) and mode in (1, L):
                            for unfold in (cnv.unfold, cnv.unfold_C):
                                np.testing.assert_array_equal(unfold(T, mode), expected)

    def test_exact_and_estimated_lower_bound(self):
        T = np.zeros((3, 3, 3)); T[np.arange(3), np.arange(3), np.arange(3)] = [4, 3, 2]
        sigmas = [np.array([4., 3., 2.]) for _ in range(3)]
        n = np.linalg.norm(T); expected = 2/n
        lb, bounds = ml.cpd_error_lower_bound(T, 2)
        np.testing.assert_allclose(bounds, expected, atol=1e-14)
        self.assertAlmostEqual(lb, expected)
        self.assertAlmostEqual(ml.estimate_cpd_error(n, sigmas, 2, T.shape), expected)
        self.assertEqual(ml.cpd_error_lower_bound(T, 3)[0], 0)
        self.assertEqual(ml.estimate_cpd_error(n, sigmas, 3, T.shape), 0)
        self.assertTrue(np.isnan(ml.estimate_cpd_error(n, [np.full(3, np.nan)]*3, 2, T.shape)))
        self.assertTrue(np.isnan(ml.estimate_cpd_error(n, [np.array([4., np.nan]), np.array([4.]), np.array([4., np.inf])], 2, T.shape)))
        self.assertAlmostEqual(ml.estimate_cpd_error(n, [np.array([4., np.nan]), sigmas[1], np.array([])], 2, T.shape), expected)
        self.assertEqual(ml.estimate_cpd_error(n, [np.full(1, np.nan)]*3, 3, T.shape), 0)
        self.assertEqual(ml.estimate_cpd_error(0, sigmas, 2, T.shape), 0)

    def test_options_idempotence(self):
        original = options(bi_method='cg_static', bi_method_maxiter=13, bi_method_tol=3e-9,
                           tol_mlsvd=[1e-6, -1], svd_n_components=3, trunc_dims=[2, 2, 2])
        copied = tfx.make_options(tfx.make_options(original))
        self.assertEqual(vars(original), vars(copied))
        self.assertEqual(copied.bi_method_parameters, ['cg_static', 13, 3e-9])
        copied.bi_method_parameters[1] = 99
        self.assertEqual(original.bi_method_parameters[1], 13)

    def test_als_returns_best_factors_when_error_increases(self):
        T, exact = rank_tensor((3, 4, 5), rank=1)
        sequence = []
        for scale in (0.9, 0.6, 0.2):
            f = [a.copy() for a in exact]; f[0] *= scale; sequence.append(f)
        with patch.object(als_module, 'als_iteration', side_effect=sequence):
            f, _, errors, _, _, _ = als_module.als(T, [a.copy() for a in exact], 1, options(method='als', maxiter=3))
        np.testing.assert_allclose(errors, [0.1, 0.4, 0.8], atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(T-reconstruct(f))/np.linalg.norm(T), min(errors))

    def test_memory_rank_fallback_without_large_allocations(self):
        dims = (100, 100, 100); R = 10
        for available, expected in ((10**9, []), (20000, [10]*3), (2000, [5]*3), (128, [2]*3)):
            with self.subTest(available=available):
                with patch.object(cmpr.psutil, 'virtual_memory', return_value=SimpleNamespace(available=available)):
                    ranks, _ = cmpr.memory_rank_heuristic(dims, R)
                self.assertEqual(ranks, expected)
        with patch.object(cmpr.psutil, 'virtual_memory', return_value=SimpleNamespace(available=1)):
            with self.assertRaises(MemoryError):
                cmpr.memory_rank_heuristic(dims, R)
        ranks, _ = cmpr.memory_rank_heuristic((1, 4, 5), 1)
        self.assertEqual(ranks, [])

    def test_float32_sparse_norm_large_and_small_values(self):
        idxs = np.array([[0, 0, 0], [1, 1, 1], [1, 0, 0]], dtype=np.int32)
        for scale in (1e20, 1e-25):
            data = (np.array([1., -2., 3.])*scale).astype(np.float32)
            with mapped(data) as d, mapped(idxs) as i:
                expected = np.linalg.norm(data.astype(np.float64))
                actual = aux.sparse_norm_out_of_core(d, i, (2, 2, 2))
                np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)

    def test_strided_memmaps_multiple_blocks(self):
        data, idxs, dims, T = sparse_fixture()
        # Noncontiguous views with negative row strides and nonzero file offsets.
        padded_data = np.zeros(2*len(data)+1, dtype=np.float64)
        padded_data[1::2] = data
        padded_idxs = np.zeros((2*len(data)+1, len(dims)), dtype=np.int32)
        padded_idxs[1::2] = idxs
        f = [np.random.default_rng(l+10).normal(size=(n, 2)) for l, n in enumerate(dims)]
        expected_norm = np.linalg.norm(T)
        expected_error = np.linalg.norm(T-reconstruct(f))/expected_norm
        with mapped(padded_data) as dm, mapped(padded_idxs) as im:
            d = dm[1::2][::-1]; i = im[1::2][::-1]
            with patch.object(aux, 'OUT_OF_CORE_CHUNK_SIZE', 2), \
                 patch.object(aux.psutil, 'virtual_memory', return_value=SimpleNamespace(available=200)):
                np.testing.assert_allclose(aux.sparse_norm_out_of_core(d, i, dims), expected_norm, rtol=1e-14)
                np.testing.assert_allclose(aux.sparse_residual_out_of_core(d, i, dims, expected_norm, f), expected_error, rtol=1e-12)
            np.testing.assert_array_equal(d, data[::-1])
            np.testing.assert_array_equal(i, idxs[::-1])

    def test_out_of_core_identity_and_explicit_truncation(self):
        T = np.zeros((3, 3, 3)); T[np.arange(3), np.arange(3), np.arange(3)] = [5, 3, 1]
        idxs = np.argwhere(T != 0).astype(np.int32); data = T[tuple(idxs.T)]
        with mapped(data) as d, mapped(idxs) as i, tempfile.TemporaryDirectory() as root:
            opt = options(svd_n_components=3, out_of_core_tempdir=root, mlsvd_shortcut=True)
            S, U, sigmas, _ = cmpr.mlsvd([d, i, T.shape], 2, opt)
            np.testing.assert_array_equal(S, T)
            for a, s in zip(U, sigmas):
                np.testing.assert_array_equal(a, np.eye(3)); self.assertTrue(np.isnan(s).all())
            opt.trunc_dims = [2, 2, 2]
            S, U, sigmas, _ = cmpr.mlsvd([d, i, T.shape], 2, opt, Tsize=np.linalg.norm(T))
            self.assertEqual(S.shape, (2, 2, 2))
            for a in U:
                np.testing.assert_allclose(a.T@a, np.eye(2), atol=1e-12)
                np.testing.assert_allclose(a@a.T, np.diag([1, 1, 0]), atol=1e-12)
            for s in sigmas:
                np.testing.assert_allclose(s[:2], [5, 3], atol=1e-12)
            self.assertAlmostEqual(np.linalg.norm(S), np.sqrt(34))
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_mlsvd_optional_tsize(self):
        T = np.zeros((3, 3, 3))
        T[np.arange(3), np.arange(3), np.arange(3)] = [5, 3, 1]
        idxs = np.argwhere(T != 0).astype(np.int32)
        data = T[tuple(idxs.T)]
        Tsize = np.linalg.norm(T)
        expected_error = 1 / np.sqrt(35)

        with mapped(data) as d, mapped(idxs) as i:
            cases = (
                ('dense', T),
                ('sparse', [data, idxs, T.shape]),
                ('out_of_core', [d, i, T.shape]),
            )
            for name, tensor in cases:
                for kwargs in ({}, {'Tsize': Tsize}):
                    with self.subTest(tensor=name, kwargs=kwargs):
                        opt = options(mlsvd_method='classic', svd_n_components=3,
                                      trunc_dims=[2, 2, 2], tol_mlsvd=0, display=-2)
                        with patch.object(aux, 'sparse_norm_out_of_core',
                                          wraps=aux.sparse_norm_out_of_core) as sparse_norm:
                            _, _, _, error = cmpr.mlsvd(tensor, 2, opt, **kwargs)
                            if name == 'out_of_core' and not kwargs:
                                sparse_norm.assert_called_once()
                            else:
                                sparse_norm.assert_not_called()
                        np.testing.assert_allclose(error, expected_error, rtol=0, atol=1e-12)

    def test_sparse_full_residual_includes_implicit_zeros(self):
        d, i, dims, T = sparse_fixture()
        f = [np.random.default_rng(5+l).normal(size=(n, 2)) for l, n in enumerate(dims)]
        expected = np.linalg.norm(T-reconstruct(f))/np.linalg.norm(T)
        np.testing.assert_allclose(ml.sparse_cpd_error(d, i, dims, np.linalg.norm(T), f), expected, rtol=1e-12)
        with mapped(d) as dm, mapped(i) as im:
            np.testing.assert_allclose(aux.sparse_residual_out_of_core(dm, im, dims, np.linalg.norm(T), f), expected, rtol=1e-12)


    def test_pca_retains_requested_energy(self):
        import TensorFox.TensorLearning as learning

        # Require the final component, exercise one variable, and test equality
        # at the requested energy threshold.
        cases = ((np.diag([3., 2., 1.]), 0.99, 3),
                 (np.array([[1.], [2.], [3.]]), 0.99, 1),
                 (np.diag([2., 2.]), 0.5, 1),
                 (np.diag([3., 2., 1.]), 0.9, 2),
                 (np.diag([3., 2., 1.]), 1.0, 3))
        for X, p, k in cases:
            with self.subTest(shape=X.shape, p=p):
                X_new, U = learning.pca(X, p)
                self.assertEqual(X_new.shape, (X.shape[0], k))
                self.assertEqual(U.shape, (X.shape[1], k))
                np.testing.assert_allclose(U.T @ U, np.eye(k), atol=1e-12)
                np.testing.assert_allclose(X_new, X @ U, atol=1e-12)
                fraction = np.linalg.norm(X_new)**2 / np.linalg.norm(X)**2
                self.assertGreaterEqual(fraction + 1e-12, p)


class ValidationTests(unittest.TestCase):
    def test_rank_order_method_validation(self):
        for shape, rank, kwargs, message in (
            ((2, 2), 1, {}, 'order'), ((1,)*13, 1, {}, 'order'),
            ((2, 2, 2), 0, {}, 'positive integer'), ((2, 2, 2), 1.5, {}, 'positive integer'),
            ((2, 2, 2), 5, {}, 'Rank must satisfy'), ((2, 3, 4), 1, {'symm': True}, 'equal dimensions'),
            ((2, 2, 2), 1, {'method': 'invalid'}, 'Wrong method'),
            ((2, 2, 2), 1, {'mlsvd_method': 'sparse'}, 'sparse method')):
            with self.subTest(shape=shape, rank=rank, kwargs=kwargs):
                with self.assertRaisesRegex(SystemExit, message):
                    tfx.cpd(np.ones(shape), rank, options(**kwargs))

    def test_invalid_sparse_values_coordinates_and_shapes(self):
        d = np.array([1., 2.]); i = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32)
        for data, idxs, dims, message in (
            (d, i[:1], (2, 2, 2), 'shape'), (d.astype(int), i, (2, 2, 2), 'floating point'),
            (d, i.astype(float), (2, 2, 2), 'integer'), (d, i, (2, 0, 2), 'positive'),
            (np.array([np.nan, 1.]), i, (2, 2, 2), 'finite'), (np.array([np.inf, 1.]), i, (2, 2, 2), 'finite'),
            (d, i-1, (2, 2, 2), 'within dims'), (d, i+1, (2, 2, 2), 'within dims'),
            (np.zeros(2), i, (2, 2, 2), 'nonzero')):
            with self.subTest(message=message, data=data, idxs=idxs):
                with mapped(data) as dm, mapped(idxs) as im:
                    with self.assertRaisesRegex(ValueError, message):
                        aux.sparse_norm_out_of_core(dm, im, dims)

    def test_mlsvd_asymmetric_truncation(self):
        T = np.random.default_rng(523).normal(size=(3, 5, 4))
        ranks = [2, 4, 3]
        opt = options(mlsvd_method='classic', svd_n_components=5,
                      trunc_dims=ranks.copy(), tol_mlsvd=0)
        S, U, sigmas, _ = cmpr.mlsvd(T, 2, opt)
        self.assertEqual(S.shape, tuple(ranks))
        self.assertEqual(opt.trunc_dims, ranks)
        expected = T
        for l, (n, r, a, sigma) in enumerate(zip(T.shape, ranks, U, sigmas)):
            self.assertEqual(a.shape, (n, r))
            np.testing.assert_allclose(a.T @ a, np.eye(r), atol=1e-12)
            M = np.moveaxis(T, l, 0).reshape(n, -1)
            np.testing.assert_allclose(sigma[:r], np.linalg.svd(M, compute_uv=False)[:r], atol=1e-10)
            expected = np.moveaxis(np.tensordot(a.T, expected, axes=(1, l)), 0, l)
        np.testing.assert_allclose(S, expected, atol=1e-10)

    def test_coordinate_value_validation_and_cleanup_after_failure(self):
        for row in ([0.5, 0, 0, 1], [2, 0, 0, 1], [-1, 0, 0, 1], [0, 0, 0, np.nan]):
            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    cnv.load_sparse_coordinate_data([np.array([row]), (2, 2, 2), False])
        with self.assertRaisesRegex(ValueError, 'boolean'):
            cnv.load_sparse_coordinate_data([np.ones((1, 4)), (2, 2, 2), 1])
        with tempfile.TemporaryDirectory() as root:
            root = Path(root); work = root/'work'; work.mkdir(); bad = root/'bad.tns'
            bad.write_text('1 1 1 2\n3 1 1 4\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'invalid sparse entry'):
                tfx.cpd([bad, (2, 2, 2), True], 1, options(out_of_core_tempdir=str(work)))
            self.assertEqual(list(work.iterdir()), [])

    def test_gzip_sampling_reproducible(self):
        import gzip
        from contextlib import redirect_stdout
        from io import StringIO
        with tempfile.TemporaryDirectory() as root:
            root = Path(root); source = root/'tensor.tns.gz'
            with gzip.open(source, 'wt', encoding='utf-8') as handle:
                handle.write('# comment\n\n')
                for n in range(1, 13):
                    handle.write(f'{n} 1 1 {n*0.5}\n')
            outputs = []
            for name in ('first', 'second'):
                with redirect_stdout(StringIO()):
                    cnv.sample_sparse_tensor(source, root/f'{name}.tns', 6, seed=52,
                                             threads=1, filter_comments=True, numpy_chunk_size=2,
                                             one_based=True, save_text=False)
                d = np.load(root/f'{name}_data.npy'); i = np.load(root/f'{name}_idxs.npy')
                self.assertEqual(d.shape, (6,)); self.assertEqual(i.shape, (6, 3))
                self.assertTrue(np.all(np.diff(i[:, 0]) > 0))
                np.testing.assert_array_equal(i[:, 1:], 0)
                np.testing.assert_allclose(d, (i[:, 0]+1)*0.5)
                self.assertFalse((root/f'{name}.tns').exists())
                outputs.append((d, i))
            for a, b in zip(*outputs):
                np.testing.assert_array_equal(a, b)

    def test_sample_numpy_conversion(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root); d = root/'data.npy'; i = root/'idxs.npy'
            for separator in (' ', ','):
                lines = [separator.join(map(str, row)).encode()+b'\n' for row in ((1, 2, 3, -2.5), (2, 1, 1, 4.5), (1, 1, 1, 1.25))]
                cnv.save_sample_numpy(None, d, i, 3, 2, True, int_type=np.int32, entries=iter(lines))
                np.testing.assert_array_equal(np.load(d), [-2.5, 4.5, 1.25])
                np.testing.assert_array_equal(np.load(i), [[0, 1, 2], [1, 0, 0], [0, 0, 0]])
                self.assertEqual(np.load(d).dtype, np.float64)
                self.assertEqual(np.load(i).dtype, np.int32)
