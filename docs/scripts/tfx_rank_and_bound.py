"""Runnable example from the Tensor Fox user guide (2.3.0 source tree)."""

import TensorFox as tfx
import numpy as np

np.random.seed(7)
T, _ = tfx.gen_rand_tensor([8, 9, 10], 2)
options = tfx.make_options()
options.num_threads = 1
rank, errors = tfx.find_rank(
    T, options=options, plot=False, trials=3,
    step=1, tol=1e-8, Rmax=4
)
print(rank, errors)


bound, mode_bounds = tfx.cpd_error_lower_bound(T, 1)
print("Lower bound:", bound)
print("Per-mode bounds:", mode_bounds)
