"""Runnable example from the Tensor Fox user guide (2.3.0 source tree)."""

import numpy as np
import TensorFox as tfx

np.random.seed(7)
T, original = tfx.gen_rand_tensor([8, 9, 10], 2)
options = tfx.make_options()
options.num_threads = 1
options.display = 3

S, U, T1_unfolding, sigmas, compression_error = tfx.mlsvd(
    T, np.linalg.norm(T), 2, options
)
print("Core:", S.shape)
print("MLSVD factor matrix shapes:", [A.shape for A in U])

T_approx = tfx.multilin_mult(U, tfx.unfold(S, 1), S.shape)
print("Relative compression error:",
      np.linalg.norm(T - T_approx) / np.linalg.norm(T))


options.svd_n_components = 5
options.trunc_dims = [3, 4, 5]
S, U, _, sigmas, e = tfx.mlsvd(T, np.linalg.norm(T), 2, options)


n, history, S, U, sigmas, ordering = tfx.find_mlsvd(
    T, options=tfx.make_options(), plot=False,
    trials=2, step=1, tol=1e-8, Rmax=8
)
