"""Runnable example from the Tensor Fox user guide (2.3.0 source tree)."""

import numpy as np
import TensorFox as tfx

x = np.linspace(0, np.pi, 20)
y = np.linspace(0, np.pi, 24)
z = np.linspace(0, 1, 16)
T = (np.einsum('i,j,k->ijk', np.sin(x), np.cos(y), 1 + z)
     + np.einsum('i,j,k->ijk', np.cos(2*x), np.sin(y), np.exp(-z)))

options = tfx.make_options()
options.num_threads = 1
factors, result = tfx.cpd(T, 2, options)
print('Relative error:', result.rel_error)
print('Stored factor entries:', sum(W.size for W in factors))
print('Dense entries:', T.size)
