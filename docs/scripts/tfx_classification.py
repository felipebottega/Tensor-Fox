"""Runnable example from the Tensor Fox user guide (2.3.0 source tree)."""

import numpy as np
import TensorFox as tfx
import TensorFox.TensorLearning as tl

rng = np.random.default_rng(15)
# Two classes with different dominant feature directions.
X0 = rng.normal(size=(40, 4)) * [3, 1, 0.2, 0.2]
X1 = rng.normal(size=(40, 4)) * [0.2, 0.2, 3, 1]

# Reserve 10 samples from each class for evaluation.
T = np.stack([X0[:30], X1[:30]], axis=2)
X_test = np.vstack([X0[30:], X1[30:]])
y_test = np.repeat([0, 1], 10)

options = tfx.make_options()
options.num_threads = 1
options.svd_n_components = 6
options.trunc_dims = [6, 4, 2]  # preserve all class directions
options.tol_mlsvd = 0
F, U2, success = tl.mlsvd_train(T, 4, options)
if not success:
    raise RuntimeError('Training did not preserve the class mode')

predictions = tl.mlsvd_predictions(X_test, F, U2, p=0.8)
print('Held-out accuracy:', np.mean(predictions == y_test))
