# Examples and tutorials

**Download runnable Python examples:** {download}`tfx_separable_function.py <scripts/tfx_separable_function.py>` · {download}`tfx_higher_order.py <scripts/tfx_higher_order.py>`

These examples connect the mathematical ideas to concrete workflows. The small examples are designed for a normal workstation; the repository notebooks may use substantially larger data or require external files.

## A separable model of a multivariate function

Suppose we sample a function of three variables on a grid:

$$
f(x,y,z)=\sin(x)\cos(y)(1+z)+\cos(2x)\sin(y)e^{-z}.
$$

The resulting tensor has a CP representation with at most two components. This is a simple version of the function-approximation application in the introduction of the thesis.

```python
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
```

This model has only 120 factor entries compared with 7,680 entries in the sampled tensor. It does not give a continuous approximation between grid points unless an interpolation rule for the factors is supplied.

## Image approximation

An RGB image is a tensor of shape `(height, width, 3)`. A CPD approximates the image using separable spatial and color factors. To run the following on your own image, install Pillow (`python -m pip install pillow`) and provide an RGB-convertible file named `input.png`.

```python
from PIL import Image
import numpy as np
import TensorFox as tfx

image = Image.open('input.png').convert('RGB')
image.thumbnail((160, 160))  # keep the example tractable
T = np.asarray(image, dtype=np.float64)
R = 15
options = tfx.make_options()
options.num_threads = 1
factors, output = tfx.cpd(T, R, options)
T_hat = tfx.cpd2tens(factors)
Image.fromarray(np.clip(np.rint(T_hat), 0, 255).astype(np.uint8)).save('approximation.png')
print('CPD error before clipping:', output.rel_error)
```

For rank greater than the color-mode dimension, use dGN or ALS rather than TT-CPD. The factor storage ratio is not the same as the compression ratio of a PNG or JPEG file, which also depends on data encoding. The rounded and clipped image may have a different error from the raw numerical approximation.

```{figure} images/image-compression.png
:alt: Original repository image next to its CPD and MLSVD approximations.

Visual comparison from the image-compression assets supplied in the Tensor Fox repository. These are historical example outputs, not a new benchmark or the output of the small script above.
```

The original [CPD image notebook](https://github.com/felipebottega/Tensor-Fox/blob/master/examples/Image_Compression_CPD.ipynb) and [MLSVD image notebook](https://github.com/felipebottega/Tensor-Fox/blob/master/examples/Image_Compression_MLSVD.ipynb) explain both compression strategies.

## Higher-order tensors

A fourth-order example comparing the three methods on the same input:

```python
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
```

A single run is useful for learning the interface, not for making performance claims. Compare several starts and use the same tensor for all methods. For timing, account for JIT compilation as explained in [Benchmarks](benchmarks.md).

## Swimmer tensor

The swimmer is a classic synthetic benchmark containing 256 images of a figure with four limbs in different positions. A CPD can recover recurrent spatial patterns, although rank and factor identifiability require careful interpretation.

```{figure} images/swimmer.png
:alt: Grid of twelve example binary swimmer images with limbs in different positions.

Selected slices of the repository's `tutorial/swimmer.npy` dataset.
```

The [swimmer notebook](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/7-first_problem.ipynb) demonstrates loading the 32 × 32 × 256 tensor, fitting a CPD and visualizing the individual rank-one terms.

## Notebooks in the repository

| Tutorial | Topics |
| --- | --- |
| [1 – First steps](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/1-first_steps.ipynb) | Basic CPD and normalization |
| [2 – Basic options](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/2-basic_options.ipynb) | Display and tolerances |
| [3 – Intermediate options](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/3-intermediate_options.ipynb) | Solver tuning |
| [4 – Advanced options](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/4-advanced_options.ipynb) | Advanced algorithm controls |
| [5 – Outputs](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/5-outputs.ipynb) | Iteration histories and diagnostics |
| [6 – Statistics and rank](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/6-statistics_and_rank_estimation.ipynb) | Multiple starts and rank search |
| [7 – First problem](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/7-first_problem.ipynb) | Swimmer dataset |
| [8 – MLSVD truncation](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/8-controlling_the_mlsvd_truncation.ipynb) | Choosing the core size |
| [9 – Convenience tools](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/9-convenience_tools.ipynb) | Utility functions |
| [10 – Conditioning](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/10-condition_number.ipynb) | Sensitivity of CPDs |
| [11 – Sparse tensors](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/11-sparse_tensors.ipynb) | Coordinate representation |
| [12 – Sparse tensors on disk](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/12-sparse_tensors_on_disk.ipynb) | Memory maps and large datasets |

For current API signatures and defaults, use the [API guide](api_guide.md) and [solver options](options.md) rather than assuming that all notebook cells reflect the latest implementation.
