"""Runnable example from the Tensor Fox user guide (2.3.0 source tree)."""

import numpy as np
import TensorFox as tfx

np.random.seed(7)
T, original_factors = tfx.gen_rand_tensor([8, 9, 10], 2)
print(T.shape)


options = tfx.make_options()
options.num_threads = 1
options.maxiter = 100

factors, output = tfx.cpd(T, 2, options)
print([W.shape for W in factors])
print("Relative error:", output.rel_error)
print("Iterations:", output.num_steps)


T_approx = tfx.cpd2tens(factors)
error = np.linalg.norm(T - T_approx) / np.linalg.norm(T)
print("Independent relative error:", error)


weights, unit_factors = tfx.normalize([W.copy() for W in factors])
print(weights)
restored = tfx.denormalize(weights, unit_factors)
