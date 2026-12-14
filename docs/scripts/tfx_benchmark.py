"""Runnable example from the Tensor Fox user guide (2.3.0 source tree)."""

import time
import numpy as np
import TensorFox as tfx

np.random.seed(7)
T, _ = tfx.gen_rand_tensor([20, 24, 28], 3)
options = tfx.make_options()
options.num_threads = 1
options.display = 0

# Exercise this exact path before measuring it.
tfx.cpd(T, 3, options)
rows = []
for _ in range(10):
    start = time.perf_counter()
    factors, output = tfx.cpd(T, 3, options)
    rows.append((time.perf_counter() - start, output.rel_error))
rows = np.asarray(rows)
print('Median seconds:', np.median(rows[:, 0]))
print('Median relative error:', np.median(rows[:, 1]))
print('Worst relative error:', np.max(rows[:, 1]))
