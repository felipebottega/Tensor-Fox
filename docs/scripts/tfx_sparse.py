"""Runnable example from the Tensor Fox user guide (2.3.0 source tree)."""

import numpy as np
import TensorFox as tfx

T = np.zeros((4, 5, 6))
T[0, 1, 2] = 3.0
T[2, 3, 4] = 2.0

data, idxs, dims = tfx.dense2sparse(T)
options = tfx.make_options()
options.num_threads = 1
factors, output = tfx.cpd([data, idxs, dims], 2, options)
print(output.rel_error)


entries = np.array([[1, 2, 3, 3.0], [3, 4, 5, 2.0]])
factors, output = tfx.cpd([entries, [4, 5, 6], True], 2, options)


values_approx = tfx.cpd2sparsetens(factors, idxs, dims)
print(values_approx)
print("Full relative error:", output.rel_error)


full_error = tfx.sparse_cpd_error(
    data, idxs, dims, np.linalg.norm(data), factors
)
