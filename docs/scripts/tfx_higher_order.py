"""Runnable example from the Tensor Fox user guide (2.3.0 source tree)."""

import numpy as np
import TensorFox as tfx

np.random.seed(7)
T, _ = tfx.gen_rand_tensor([5, 6, 7, 8], 2)
for method in ('dGN', 'als', 'ttcpd'):
    options = tfx.make_options()
    options.method = method
    options.num_threads = 1
    options.trials = 3
    factors, output = tfx.cpd(T, 2, options)
    print(method, output.rel_error, [W.shape for W in factors])
