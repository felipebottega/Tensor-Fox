"""Tensor Train CPD, including intermediate compression and epochs."""
import unittest
import numpy as np
import TensorFox as tfx
from test_helpers import options, rank_tensor, assert_cpd


class TensorTrainTests(unittest.TestCase):
    def test_tensor_train_options(self):
        T, _ = rank_tensor((3, 4, 3, 5), rank=2)
        for tol, epochs in ((1e-16, 1), ([1e-6, -1], 1), (1e-16, 5)):
            with self.subTest(tol=tol, epochs=epochs):
                np.random.seed(2026)
                f, out = tfx.cpd(T, 2, options(method='ttcpd', tol_mlsvd=tol,
                                               epochs=epochs, trials=10, maxiter=200,
                                               bi_method='als', bi_method_maxiter=200,
                                               bi_method_tol=1e-10))
                assert_cpd(self, T, f, out, 2, target=1e-5)

    def test_third_order_tensor_train(self):
        T, _ = rank_tensor((3, 4, 5), rank=1)
        np.random.seed(52)
        f, out = tfx.cpd(T, 1, options(method='ttcpd', trials=5))
        assert_cpd(self, T, f, out, 1, target=1e-6)
