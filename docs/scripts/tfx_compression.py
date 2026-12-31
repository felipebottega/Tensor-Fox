"""Runnable example from the Tensor Fox user guide."""

import numpy as np
import TensorFox as tfx

np.random.seed(7)
T, original = tfx.gen_rand_tensor([8, 9, 10], 2)
options = tfx.make_options()
options.num_threads = 1
options.display = 3

S, U, sigmas, compression_error = tfx.mlsvd(
    T, 2, options
)
print("Core:", S.shape)
print("MLSVD factor matrix shapes:", [A.shape for A in U])

T_approx = tfx.multilin_mult(U, tfx.unfold(S, 1), S.shape)
print("Relative compression error:",
      np.linalg.norm(T - T_approx) / np.linalg.norm(T))


# Use default options, with an automatically computed or previously known norm.
S, U, sigmas, compression_error = tfx.mlsvd(T, 2)
S, U, sigmas, compression_error = tfx.mlsvd(T, 2, Tsize=np.linalg.norm(T))


options.svd_n_components = 5
options.trunc_dims = [3, 4, 5]
S, U, sigmas, e = tfx.mlsvd(T, 2, options)


n, history, S, U, sigmas = tfx.find_mlsvd(
    T, options=tfx.make_options(), plot=False,
    trials=2, step=1, tol=1e-8, Rmax=8
)
