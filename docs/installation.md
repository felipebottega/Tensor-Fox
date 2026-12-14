# Installation

Tensor Fox is distributed on [PyPI](https://pypi.org/project/TensorFox/) as `TensorFox`. The examples in this manual target the 2.3.0 source tree and use Python 3.12 as the recommended reference environment. The package uses NumPy, SciPy and Numba for its numerical computations. A CUDA installation is not required.

## Install the package

In an existing Python environment, run:

```bash
python -m pip install TensorFox
```

For an isolated environment, use your preferred environment manager. For example, with Python's standard `venv`:

```bash
python -m venv tfx_env
```

Activate it on Windows PowerShell with `tfx_env\Scripts\Activate.ps1`, or on Linux/macOS with `source tfx_env/bin/activate`, then install the package. The package metadata declares its Python dependencies, so pip resolves compatible versions. A fresh environment is advisable to avoid conflicts between numerical libraries.

## Verify the installation

In Python or a Jupyter notebook:

```python
import TensorFox as tfx
import numpy as np

print(tfx.__version__)
print(tfx.__file__)
print(np.__version__)
```

The file path is useful when multiple Python environments are installed. In notebooks, check that the selected kernel belongs to the same environment as the installed package.

## Install from source

For development, clone or download the [repository](https://github.com/felipebottega/Tensor-Fox) and install it from the repository root:

```bash
python -m pip install -e .
```

The editable installation exposes the package under `modules/TensorFox/` and allows source changes to be picked up by subsequent Python sessions.

## Optional: Intel MKL

Tensor Fox makes extensive use of matrix multiplications, QR factorizations and singular value decompositions. A fast BLAS/LAPACK backend is therefore useful even for sparse computations. Intel MKL is optional, not a prerequisite. Performance depends on CPU architecture, matrix sizes and thread configuration.

With [Miniforge](https://github.com/conda-forge/miniforge) on a supported platform, a possible environment is:

```bash
conda create -n tfx_env -c conda-forge python=3.12 numpy scipy numba scikit-learn psutil pandas matplotlib ipython pip "libblas=*=*_mkl" "liblapack=*=*_mkl"
conda activate tfx_env
python -m pip install TensorFox
```

MKL variants depend on the operating system and architecture. If the solver cannot resolve these packages, use the standard NumPy/SciPy distribution instead. Install `notebook` and `ipykernel` if you want to use the supplied notebooks, and `threadpoolctl` if you want to inspect or limit BLAS thread pools.

## First execution and JIT compilation

Numba compiles numerical kernels on demand. The first invocation of a new signature can take longer than later calls. For timing experiments, use `tfx.warmup(3)` for third-order tensors, or a list such as `tfx.warmup([3, 4])`. Warm-up itself is a computational task and does not cover every possible signature.

Continue with the [quickstart](quickstart.md) to compute your first CPD.
