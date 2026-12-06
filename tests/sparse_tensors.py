"""Sparse CPD in memory, on disk and through all documented input formats."""
from contextlib import redirect_stdout, ExitStack
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
from test_helpers import order_progress
import unittest
from unittest.mock import patch
import numpy as np
import TensorFox as tfx
import TensorFox.Critical as crt
import TensorFox.Compression as cmpr
from test_helpers import options, sparse_fixture, mapped, assert_cpd, HERE


class SparseCPDTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(117)
        self.data, self.idxs, self.dims, self.T = sparse_fixture()

    def test_all_input_formats(self):
        with tempfile.TemporaryDirectory() as root, ExitStack() as stack:
            root = Path(root)
            work = root/'work'; work.mkdir()
            data, idxs, dims, T = self.data, self.idxs, self.dims, self.T
            dmap = stack.enter_context(mapped(data)); imap = stack.enter_context(mapped(idxs))
            coordinates = np.column_stack((idxs, data))
            np.save(root/'coordinates.npy', coordinates)
            cmap = np.load(root/'coordinates.npy', mmap_mode='r')
            stack.callback(cmap._mmap.close)
            np.savetxt(root/'data.txt', data)
            np.savetxt(root/'idxs.txt', idxs, fmt='%d')
            np.savetxt(root/'dims.txt', dims, fmt='%d')
            np.savetxt(root/'tensor.tns', np.column_stack((idxs+1, data)),
                       fmt=['%d']*len(dims)+['%.17g'], header='one-based coordinates')
            paths = [HERE/f'sparse_{k}.npy' for k in ('data', 'idxs', 'dims')]
            cases = [
                ('arrays', [data, idxs, dims]), ('memmaps', [dmap, imap, dims]),
                ('only values mapped', [dmap, idxs, dims]), ('only indices mapped', [data, imap, dims]),
                ('npy paths', paths), ('mixed files and caller-owned mapping', [dmap, paths[1], paths[2]]),
                ('separate text', [root/'data.txt', root/'idxs.txt', root/'dims.txt']),
                ('coordinates zero-based', [coordinates, dims, False]),
                ('coordinates one-based', [np.column_stack((idxs+1, data)), dims, True]),
                ('coordinate npy', [root/'coordinates.npy', dims, False]),
                ('coordinate mmap', [cmap, dims, False]),
                ('coordinate text', [root/'tensor.tns', dims, True]),
            ]
            for name, source in cases:
                with self.subTest(format=name):
                    np.random.seed(117)
                    f, out = tfx.cpd(source, 1, options(method='als', initialization='smart',
                                                       out_of_core_tempdir=str(work), refine=True,
                                                       bi_method='cg_static', bi_method_maxiter=7))
                    assert_cpd(self, T, f, out, 1, target=1e-5, error_atol=5e-8)
                    self.assertFalse(out.options.refine)
                    self.assertEqual(out.options.bi_method_parameters[:2], ['cg_static', 7])
                    self.assertEqual(list(work.iterdir()), [])
                    np.testing.assert_array_equal(dmap, data)
                    np.testing.assert_array_equal(imap, idxs)
                    np.testing.assert_array_equal(cmap, coordinates)

    def test_out_of_core_dgn_and_projected_error(self):
        # Force actual compression loss rather than testing only exact rank-1 input.
        data = self.data.copy(); data[0] += 4
        T = self.T.copy(); T[tuple(self.idxs.T)] = data
        with tempfile.TemporaryDirectory() as root, mapped(data) as d, mapped(self.idxs) as i:
            messages = StringIO()
            with redirect_stdout(messages):
                f, out = tfx.cpd([d, i, self.dims], 1, options(method='dGN', initialization='smart',
                                svd_n_components=1, display=1, out_of_core_tempdir=root))
            self.assertIn('out-of-core / memory-mapped', messages.getvalue())
            self.assertIn('nnz = 18', messages.getvalue())
            error = assert_cpd(self, T, f, out, 1, target=0.3)
            self.assertGreater(error, 1e-3)
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_in_memory_gram_path_and_fallback(self):
        opt = options(method='als', initialization='smart')
        with patch.object(cmpr, 'randomized_svd', wraps=cmpr.randomized_svd) as svd:
            f, out = tfx.cpd([self.data, self.idxs, self.dims], 1, opt)
        self.assertEqual(svd.call_count, 3)
        self.assertTrue(all(c.args[0].shape[0] == c.args[0].shape[1] for c in svd.call_args_list))
        assert_cpd(self, self.T, f, out, 1, target=1e-5, error_atol=5e-8)
        with patch.object(cmpr.cnv, 'sparse_unfold', side_effect=MemoryError('simulated allocation failure')):
            with patch.object(cmpr, 'mlsvd_out_of_core', wraps=cmpr.mlsvd_out_of_core) as fallback:
                f, out = tfx.cpd([self.data, self.idxs, self.dims], 1, opt)
            self.assertEqual(fallback.call_count, 1)
        assert_cpd(self, self.T, f, out, 1, target=1e-5, error_atol=5e-8)

    def test_orders_3_to_12(self):
        # Two nonzeros with a shared fiber, exactly rank one. No random retry loop.
        for L in range(3, 13):
            with order_progress(self, L):
                with self.subTest(order=L):
                    dims = (2,)*L
                    idxs = np.zeros((2, L), dtype=np.int32); idxs[1, 1] = 1
                    data = np.array([2., -3.]); T = np.zeros(dims); T[tuple(idxs.T)] = data
                    f, out = tfx.cpd([data, idxs, dims], 1, options(method='als', initialization='smart', maxiter=20))
                    assert_cpd(self, T, f, out, 1, target=1e-6, error_atol=5e-8)

    def test_sparse_compression_is_mandatory(self):
        for tol in (-1, [1e-6, -1]):
            with self.subTest(tol=tol), redirect_stdout(StringIO()):
                f, out = tfx.cpd([self.data, self.idxs, self.dims], 1,
                                 options(method='als', initialization='smart', tol_mlsvd=tol))
                assert_cpd(self, self.T, f, out, 1, target=1e-6, error_atol=5e-8)

    def test_high_order_rank_two(self):
        # Two rank-one terms with disjoint support in every mode.
        dims = (4, 3, 5, 4)
        f = [np.zeros((n, 2)) for n in dims]
        for a in f:
            a[0, 0] = 1; a[1, 0] = -0.5; a[2, 1] = 2
        from test_helpers import reconstruct
        T = reconstruct(f)
        idxs = np.argwhere(T != 0).astype(np.int32)
        data = T[tuple(idxs.T)]
        order = np.random.default_rng(82).permutation(len(data))
        data, idxs = data[order], idxs[order]
        for method in ('als', 'dGN', 'ttcpd'):
            for disk in (False, True):
                with self.subTest(method=method, disk=disk), ExitStack() as stack:
                    np.random.seed(83)
                    root = stack.enter_context(tempfile.TemporaryDirectory())
                    d = stack.enter_context(mapped(data)) if disk else data
                    i = stack.enter_context(mapped(idxs)) if disk else idxs
                    opt = options(method=method, svd_n_components=2, out_of_core_tempdir=root,
                                  initialization='smart' if method != 'ttcpd' else 'random',
                                  maxiter=150, trials=15)
                    factors, out = tfx.cpd([d, i, dims], 2, opt)
                    assert_cpd(self, T, factors, out, 2, target=1e-5, error_atol=5e-8)
                    self.assertEqual(list(Path(root).iterdir()), [])

    def test_external_sort_real_merge(self):
        # Simulate a small available-memory budget *only* in external sorting.
        # Verify multiple runs and merge using real routines, not fake results.
        with mapped(self.data) as d, mapped(self.idxs) as i, tempfile.TemporaryDirectory() as root:
            order = np.argsort(-self.dims)
            for mode in range(3):
                with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir=root) as sub:
                    with patch.object(crt.psutil, 'virtual_memory', return_value=SimpleNamespace(available=850)):
                        with patch.object(crt, 'merge_sorted_fibers', wraps=crt.merge_sorted_fibers) as merge:
                            records = crt.sorted_fibers(d, i, mode, order, sub, dims=self.dims[order])
                    try:
                        self.assertGreaterEqual(merge.call_count, 2)
                        expected = crt.sorted_fibers_in_memory(self.data, self.idxs, mode, order)
                        # Compare values/coordinates, not storage dtype.
                        for name in expected.dtype.names:
                            np.testing.assert_array_equal(records[name], expected[name])
                    finally:
                        records._mmap.close()
