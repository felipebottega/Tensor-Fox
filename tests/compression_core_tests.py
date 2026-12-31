"""Compression, initialization and disk-backed numerical kernels."""
import tempfile
from test_helpers import order_progress
import unittest
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import numba
import TensorFox as tfx
import TensorFox.Compression as cm
import TensorFox.Critical as crt
import TensorFox.Initialization as ini
import TensorFox.MultilinearAlgebra as ml
from test_helpers import options, mapped, reconstruct, rank_tensor, assert_cpd


def project(T, matrices):
    for l, a in enumerate(matrices):
        T = np.moveaxis(np.tensordot(a, T, axes=(1,l)), 0, l)
    return T


@contextmanager
def threads(n):
    old = numba.get_num_threads()
    numba.set_num_threads(min(n, numba.config.NUMBA_NUM_THREADS))
    try:
        yield
    finally:
        numba.set_num_threads(old)


class CompressionCoreTests(unittest.TestCase):
    def test_dense_mlsvd_reference_all_orders(self):
        rng = np.random.default_rng(81)
        for L in range(3,13):
            with order_progress(self, L):
                dims = (4,3)+(2,)*(L-2)
                T = rng.normal(size=dims)
                for method in ('seq','classic'):
                    with self.subTest(order=L, method=method):
                        np.random.seed(82)
                        S,U,_,_ = cm.mlsvd(T,2,options(mlsvd_method=method,svd_n_components=2))
                        X = T
                        for l,a in enumerate(U):
                            np.testing.assert_allclose(a.T@a,np.eye(a.shape[1]),atol=2e-12)
                            source = X if method=='seq' else T
                            M = np.moveaxis(source,l,0).reshape(dims[l],-1)
                            u,s,_ = np.linalg.svd(M,full_matrices=False)
                            np.testing.assert_allclose(a@a.T,u[:,:a.shape[1]]@u[:,:a.shape[1]].T,atol=2e-8)
                            X = np.moveaxis(np.tensordot(a.T,X,axes=(1,l)),0,l)
                        np.testing.assert_allclose(S,project(T,[a.T for a in U]),atol=2e-10)
                        np.testing.assert_allclose(np.linalg.norm(T-project(S,U))**2,np.linalg.norm(T)**2-np.linalg.norm(S)**2,atol=2e-9)

    def test_mlsvd_optional_options(self):
        T = np.zeros((4, 5, 6))
        T[0, 0, 0], T[1, 1, 1] = 5., 3.
        idxs = np.argwhere(T != 0).astype(np.int32)
        data = T[tuple(idxs.T)]
        Tsize = np.linalg.norm(T)

        with threads(1), mapped(data) as d, mapped(idxs) as i:
            cases = (
                ('dense', T),
                ('sparse', [data, idxs, T.shape]),
                ('out_of_core', [d, i, T.shape]),
            )
            for name, tensor in cases:
                reference, _, _, _ = tfx.mlsvd(tensor, 2, tfx.make_options(), Tsize=Tsize)
                calls = (
                    ('omitted', {}),
                    ('explicit_none', {'options': None}),
                    ('only_tsize', {'Tsize': Tsize}),
                    ('none_and_tsize', {'options': None, 'Tsize': Tsize}),
                )
                for label, kwargs in calls:
                    with self.subTest(tensor=name, call=label):
                        S, U, sigmas, error = tfx.mlsvd(tensor, 2, **kwargs)
                        self.assertEqual(S.shape, reference.shape)
                        self.assertEqual(len(U), T.ndim)
                        self.assertEqual(len(sigmas), T.ndim)
                        self.assertIsNone(error)  # Default display=0.
                        for n, r, a in zip(T.shape, S.shape, U):
                            self.assertEqual(a.shape, (n, r))
                            np.testing.assert_allclose(a.T @ a, np.eye(r), atol=1e-12)
                        np.testing.assert_allclose(S, project(T, [a.T for a in U]), atol=1e-12)
                        np.testing.assert_allclose(project(S, U), T, atol=1e-12)

    def test_implicit_gram_long_fibers_and_permutations(self):
        rng=np.random.default_rng(96)
        dims=(11,5,7)
        T=rng.normal(size=dims); T[:,1:,:]*=(rng.random((11,4,7))>.75)
        T[3,:,:]=0; T[:,2,:]=0
        idx=np.argwhere(T!=0).astype(np.int32); data=T[tuple(idx.T)]
        p=rng.permutation(len(data)); idx=idx[p]; data=data[p]
        order=np.array([2,0,1]); logical=T.transpose(order)
        with mapped(data) as d,mapped(idx) as i,threads(2):
            for l in range(3):
                with self.subTest(mode=l), tempfile.TemporaryDirectory() as root:
                    rec=crt.sorted_fibers(d,i,l,order,root,dims=logical.shape)
                    try:
                        M=np.moveaxis(logical,l,0).reshape(logical.shape[l],-1)
                        active=np.flatnonzero(np.any(M!=0,axis=1)); row_map=np.full(M.shape[0],-1,dtype=np.int64); row_map[active]=np.arange(len(active))
                        X=rng.normal(size=(len(active),13)); expected=M[active]@(M[active].T@X)
                        for block in (1,3,17,1000):
                            np.testing.assert_allclose(crt.gram_active_matmat_out_of_core(rec,row_map,X,block_size=block),expected,atol=2e-10)
                    finally:
                        # Only legacy memmaps own a mapping; current records are
                        # RAM arrays or descriptors owned by TemporaryDirectory.
                        if isinstance(rec, np.memmap):
                            rec._mmap.close()

    def test_sparse_core_blocked_contractions(self):
        rng=np.random.default_rng(172)
        for dims in ((7,3,5),(3,4,2,5),(2,)*12):
            with order_progress(self, len(dims)):
                L=len(dims); T=rng.normal(size=dims); T[rng.random(dims)>.18]=0
                idx=np.argwhere(T!=0).astype(np.int32); data=T[tuple(idx.T)]
                p=rng.permutation(len(data)); idx=idx[p]; data=data[p]
                order=np.roll(np.arange(L),1); X=T.transpose(order)
                for identity in (False,True):
                    with self.subTest(dims=dims,identity=identity):
                        UT=[rng.normal(size=(2,n)) for n in X.shape]
                        if identity:
                            l=min(range(L),key=lambda j:X.shape[j]); UT[l]=np.eye(X.shape[l])
                        expected=project(X,UT)
                        np.testing.assert_allclose(ml.sparse_multilin_mult(UT,data,idx[:,order].astype(np.uint64),X.shape),expected,atol=3e-9,rtol=2e-10)
                        with mapped(data) as d,mapped(idx) as i:
                            actual=ml.sparse_multilin_mult_out_of_core(UT,d,i,order,block_size=7)
                            np.testing.assert_allclose(actual,expected,atol=3e-9,rtol=2e-10)

    def test_smart_sort_large_path_and_stability(self):
        rng=np.random.default_rng(91)
        T=rng.integers(-25,26,size=(19,23,17)).astype(float); T.flat[::19]=-0.
        for X in (T,np.asfortranarray(T),T[::-2,:,::2]):
            expected=np.argsort(-np.abs(X.ravel()),kind='stable'); before=X.copy()
            for method in ('radix','intro'):
                with self.subTest(shape=X.shape,method=method),threads(2):
                    actual=ini.argsort_abs(X,method=method,small_threshold=0)
                    np.testing.assert_array_equal(actual,expected)
                    np.testing.assert_array_equal(X,before)

    def test_smart_initialization_merges_fibers(self):
        for L in (3,6,9,12):
            with order_progress(self, L):
                S=np.zeros((3,)+(2,)*(L-1)); S[(0,)*L]=5; S[(1,)+(0,)*(L-1)]=-4; S[(2,)+(1,)*(L-1)]=3
                f=ini.smart(S,S.shape,2)
                np.testing.assert_allclose(reconstruct(f),S,atol=1e-12)

    def test_out_of_core_dgn_high_orders(self):
        for L in (3,6,9,12):
            with order_progress(self, L):
                dims=(4,3)+(3,)*(L-2)
                # Sparse, rank two, with inactive rows and a nontrivial shared fiber.
                # Generate only the nonzero entries, without dense original allocation.
                idx=np.array([(0,)*L,(2,)+(0,)*(L-1),(1,)*L],dtype=np.int32)
                data=np.array([1.,-.5,.9**L]); p=np.array([2,0,1]); idx=idx[p]; data=data[p]
                with self.subTest(order=L),mapped(data) as d,mapped(idx) as i,tempfile.TemporaryDirectory() as root:
                    np.random.seed(901+L)
                    a,out=tfx.cpd([d,i,dims],2,options(method='dGN',initialization='smart',svd_n_components=2,maxiter=60,out_of_core_tempdir=root))
                    # Independent sparse residual using factor Gram matrices and observed entries.
                    G=np.ones((2,2)); values=np.ones((len(data),2))
                    for l,b in enumerate(a):
                        self.assertEqual(b.shape,(dims[l],2)); self.assertTrue(np.isfinite(b).all())
                        G*=b.T@b; values*=b[idx[:,l],:]
                    residual=max(0.,data@data+G.sum()-2*data@values.sum(axis=1))
                    error=np.sqrt(residual/(data@data))
                    self.assertLess(error,2e-5); self.assertAlmostEqual(error,out.rel_error,places=6)
                    self.assertEqual(list(Path(root).iterdir()),[])

    def test_parallel_implicit_gram_csr_path(self):
        from unittest.mock import patch
        from scipy.sparse import coo_matrix
        rng=np.random.default_rng(1109)
        dims=(128,64,64)
        flat=rng.choice(np.prod(dims),size=60000,replace=False)
        idx=np.column_stack(np.unravel_index(flat,dims)).astype(np.int32)
        data=rng.normal(size=len(idx))
        M=coo_matrix((data,(idx[:,0],idx[:,1]*dims[2]+idx[:,2])),shape=(dims[0],dims[1]*dims[2])).tocsr()
        X=rng.normal(size=(dims[0],32)); expected=M@(M.T@X)
        with mapped(data) as d,mapped(idx) as i,threads(2),tempfile.TemporaryDirectory() as root:
            rec=crt.sorted_fibers(d,i,0,np.arange(3),root,dims=dims)
            try:
                with patch.object(crt,'gram_block_forward',wraps=crt.gram_block_forward) as forward:
                    actual=crt.gram_active_matmat_out_of_core(rec,np.arange(dims[0],dtype=np.int64),X,block_size=40000)
                if numba.get_num_threads()>1:
                    self.assertGreater(forward.call_count,0,'Parallel CSR path was not exercised')
                np.testing.assert_allclose(actual,expected,rtol=2e-10,atol=2e-9)
            finally:
                if isinstance(rec, np.memmap):
                    rec._mmap.close()

    def test_out_of_core_huge_logical_tensor(self):
        dims=(10001,30003,20002)
        idx=np.array([[0,7,3],[10000,7,3],[0,30002,3],[10000,30002,3],
                      [0,7,20001],[10000,7,20001],[0,30002,20001],[10000,30002,20001]],dtype=np.int32)
        data=np.array([2.,-1.,4.,-2.,6.,-3.,12.,-6.]); p=np.array([7,2,5,0,4,1,3,6]); idx=idx[p]; data=data[p]
        with mapped(data) as d,mapped(idx) as i,tempfile.TemporaryDirectory() as root:
            np.random.seed(122)
            f,out=tfx.cpd([d,i,dims],1,options(method='dGN',initialization='smart',svd_n_components=1,maxiter=40,out_of_core_tempdir=root))
            for a,n in zip(f,dims):
                self.assertEqual(a.shape,(n,1)); self.assertTrue(np.isfinite(a).all())
            values=np.prod([a[idx[:,l],0] for l,a in enumerate(f)],axis=0)
            norm2=np.prod([np.sum(a*a) for a in f]); err=np.sqrt(max(0.,data@data+norm2-2*data@values)/(data@data))
            self.assertLess(err,1e-6); self.assertAlmostEqual(out.rel_error,err,places=6)
            self.assertEqual(list(Path(root).iterdir()),[])
