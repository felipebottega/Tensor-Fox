"""Runnable example from the Tensor Fox user guide (2.3.0 source tree)."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import TensorFox as tfx

with TemporaryDirectory() as directory:
    p = Path(directory)
    np.save(p / 'data.npy', np.array([3.0, 2.0]))
    np.save(p / 'idxs.npy', np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int64))
    np.save(p / 'dims.npy', np.array([4, 5, 6]))

    options = tfx.make_options()
    options.out_of_core_tempdir = directory
    options.num_threads = 1
    factors, output = tfx.cpd(
        [p / 'data.npy', p / 'idxs.npy', p / 'dims.npy'],
        2, options
    )
    print(output.rel_error)
