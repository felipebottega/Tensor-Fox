"""Independent numerical references for the central solvers."""
from test_helpers import order_progress
import unittest
import numpy as np
import TensorFox as tfx
import TensorFox.GaussNewton as gn
import TensorFox.Auxiliar as aux
from test_helpers import options, reconstruct, rank_tensor, assert_cpd


def jacobian(factors):
    columns = []
    for l, a in enumerate(factors):
        for r in range(a.shape[1]):
            for i in range(a.shape[0]):
                v = np.zeros(a.shape[0]); v[i] = 1
                term = [v if j == l else b[:, r] for j, b in enumerate(factors)]
                x = term[0]
                for b in term[1:]:
                    x = np.multiply.outer(x, b)
                columns.append(x.ravel())
    return np.column_stack(columns)


class CoreSolverTests(unittest.TestCase):
    def test_dgn_gradient_and_matrix_vector_all_orders(self):
        rng = np.random.default_rng(312)
        for L in range(3, 13):
            with order_progress(self, L):
                dims = (3, 2) + (2,)*(L-2)
                R = 2
                f = [rng.normal(size=(n, R)) for n in dims]
                J = jacobian(f)
                T = reconstruct(f) + rng.normal(size=dims)*0.1
                expected = J.T @ (reconstruct(f)-T).ravel()
                for layout in ('C', 'F', 'strided'):
                    with self.subTest(order=L, layout=layout):
                        if layout == 'strided':
                            buf = np.zeros((2*dims[0], *dims[1:])); buf[::2] = T
                            X = buf[::2]
                        else:
                            X = np.array(T, order=layout)
                        d = gn.prepare_data(dims, R)
                        Gr, P1, P2, A, B, W, result, tmp = d[:8]
                        offsets = d[10]
                        gn.gramians(f, Gr, P1, P2)
                        g = gn.compute_grad(X, f, P1, d[16], d[18], d[19], dims, offsets)
                        np.testing.assert_allclose(g, expected, atol=2e-9, rtol=2e-9)
                        v = rng.normal(size=J.shape[1])
                        for l in range(L):
                            V = v[offsets[l]:offsets[l+1]].reshape(R, dims[l])
                            A[l] = V @ f[l]; B[l][:] = V.T @ P1[l]
                        z = gn.matvec(f, P2, W, result, tmp, d[15], A, B, dims, offsets)
                        np.testing.assert_allclose(z, J.T @ (J @ v), atol=2e-8, rtol=2e-10)

    def test_dgn_rank_two_all_orders(self):
        for L in range(3, 13):
            with order_progress(self, L):
                dims = (3, 2) + (2,)*(L-2)
                T, f = rank_tensor(dims, seed=100+L)
                rng = np.random.default_rng(200+L)
                for tol in (-1, 1e-12):
                    with self.subTest(order=L, compression=tol):
                        np.random.seed(300+L)
                        init = [a + .025*rng.normal(size=a.shape) for a in f]
                        a, out = tfx.cpd(T, 2, options(method='dGN', inner_method='cg_static',
                            cg_maxiter=30, maxiter=60, tol_mlsvd=tol, initialization=init))
                        assert_cpd(self, T, a, out, 2, target=2e-5)

    def test_dgn_nonorthogonal_noisy_scaled(self):
        rng = np.random.default_rng(615)
        for dims, R in (((5, 4, 6), 3), ((3, 4, 3, 4, 3), 2)):
            with order_progress(self, len(dims)):
                f = [rng.normal(size=(n,R)) for n in dims]
                for a in f:
                    a[:,1] = a[:,0] + .3*a[:,1]
                    a /= np.linalg.norm(a, axis=0)
                T = reconstruct(f); T += .001*np.linalg.norm(T)*rng.normal(size=dims)/np.sqrt(T.size)
                for scale in (1e-4, 1., 1e4):
                    with self.subTest(dims=dims, rank=R, scale=scale):
                        init = [a.copy()*scale**(1/len(dims)) for a in f]
                        init[0] *= .95
                        X = scale*T
                        initial = np.linalg.norm(X-reconstruct(init))/np.linalg.norm(X)
                        np.random.seed(715)
                        a, out = tfx.cpd(X, R, options(method='dGN', inner_method='cg_static',
                            cg_maxiter=40, maxiter=80, tol_mlsvd=-1, initialization=init))
                        error = assert_cpd(self, X, a, out, R)
                        self.assertLess(error, initial*.8)

    def test_tt_cores_and_error_all_orders(self):
        for L in range(3, 13):
            with order_progress(self, L):
                with self.subTest(order=L):
                    T, _ = rank_tensor((3,)+(2,)*(L-1), seed=500+L)
                    np.random.seed(600+L)
                    G = tfx.cpdtt(T, 2)
                    X = G[0]
                    for core in G[1:]:
                        X = np.tensordot(X, core, axes=([-1],[0]))
                    np.testing.assert_allclose(X, T, atol=2e-12, rtol=2e-10)
                    X0 = T + .01*np.ones(T.shape)
                    expected = np.linalg.norm(X0-X)/np.linalg.norm(X0)
                    np.testing.assert_allclose(aux.tt_error(X0, G, X0.shape, L), expected, atol=1e-10)

    def test_ttcpd_high_orders_with_dgn_inner_solver(self):
        for L in (4, 6, 8, 10, 12):
            with order_progress(self, L):
                T, _ = rank_tensor((3,)+(2,)*(L-1), seed=700+L)
                for tol in (1e-12, [1e-12, -1]):
                    with self.subTest(order=L, tolerance=tol):
                        np.random.seed(800+L)
                        f, out = tfx.cpd(T, 2, options(method='ttcpd', trials=8, epochs=1,
                            maxiter=100, tol_mlsvd=tol, bi_method='cg_static',
                            bi_method_maxiter=50, bi_method_tol=1e-9))
                        assert_cpd(self, T, f, out, 2, target=2e-4)

    def test_dgn_regularized_cg_step_against_dense_system(self):
        rng = np.random.default_rng(447)
        for dims, R in (((5,4,3),3), ((4,3,5,3,2),2), ((2,)*9,2)):
            with order_progress(self, len(dims)):
                f = [rng.normal(size=(n,R)) for n in dims]
                J = jacobian(f)
                T = reconstruct(f) + rng.normal(size=dims)*.1
                H = J.T @ J
                grad = J.T @ (T-reconstruct(f)).ravel()
                # Each diagonal is the product of squared column norms in the other modes.
                diag = np.diag(H)
                gamma = np.sqrt(diag*np.max(diag))
                for damp in (1e-3, .1, 2.):
                    with self.subTest(dims=dims, rank=R, damping=damp):
                        d = gn.prepare_data(dims,R)
                        y, g, Hg, _, _ = gn.cg(T,f,d,np.zeros(len(grad)),damp,4*len(grad),1e-13,options())
                        expected = np.linalg.solve(H + damp*np.diag(gamma),grad)
                        np.testing.assert_allclose(g,grad,atol=1e-9,rtol=1e-9)
                        np.testing.assert_allclose(Hg,H@grad,atol=1e-6,rtol=1e-9)
                        np.testing.assert_allclose(y,expected,atol=1e-8,rtol=1e-7)

    def test_dgn_dogleg_trust_region(self):
        H = np.diag([1.,4.,10.]); g = np.array([2.,-1.,3.])
        y = np.linalg.solve(H,g); sd = (g@g)/(g@H@g)*g
        for delta in (.2, (np.linalg.norm(sd)+np.linalg.norm(y))/2, 2*np.linalg.norm(y)):
            with self.subTest(radius=delta):
                x = gn.dogleg(y,g,H@g,delta)
                self.assertLessEqual(np.linalg.norm(x),delta+1e-12)
                if delta < np.linalg.norm(sd):
                    np.testing.assert_allclose(x,delta*g/np.linalg.norm(g),atol=1e-12)
                elif delta >= np.linalg.norm(y):
                    np.testing.assert_allclose(x,y,atol=1e-12)
                else:
                    self.assertAlmostEqual(np.linalg.norm(x),delta,places=12)
                    beta = (x-sd)@(y-sd)/np.sum((y-sd)**2)
                    self.assertGreater(beta,0); self.assertLess(beta,1)
                    np.testing.assert_allclose(x,sd+beta*(y-sd),atol=1e-12)

    def test_dgn_moderate_rank_with_actual_compression(self):
        T, f = rank_tensor((11,9,13,10),rank=8,seed=110)
        rng = np.random.default_rng(111)
        for method in ('seq','classic'):
            with self.subTest(compression=method):
                np.random.seed(112)
                init = [a+.02*rng.normal(size=a.shape) for a in f]
                a,out = tfx.cpd(T,8,options(method='dGN',initialization=init,
                    inner_method='cg_static',cg_maxiter=40,maxiter=80,
                    mlsvd_method=method,svd_n_components=8,refine=True))
                assert_cpd(self,T,a,out,8,target=2e-5)
