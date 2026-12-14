# Quickstart

**Download runnable Python examples:** {download}`tfx_quickstart.py <scripts/tfx_quickstart.py>`

In this guide you will construct a small tensor, recover a low-rank representation, and check its accuracy independently. No external datasets are needed.

## 1. Construct a tensor with a known decomposition

A CPD is a sum of rank-one tensors. For a tensor of shape `(8, 9, 10)` with two components, the factor matrices have shapes `(8, 2)`, `(9, 2)` and `(10, 2)`.

```python
import numpy as np
import TensorFox as tfx

np.random.seed(7)
T, original_factors = tfx.gen_rand_tensor([8, 9, 10], 2)
print(T.shape)
```

The generator draws Gaussian factor entries and constructs their CPD. This produces a tensor of rank at most two; for generic factors it has rank two. Unlike arbitrary random entries in a dense array, this is a useful test with a known low-rank model.

## 2. Fit a CPD

```python
options = tfx.make_options()
options.num_threads = 1
options.maxiter = 100

factors, output = tfx.cpd(T, 2, options)
print([W.shape for W in factors])
print("Relative error:", output.rel_error)
print("Iterations:", output.num_steps)
```

`cpd` returns the factor matrices in the original axis order, followed by an object with information about the computation. Its exact type depends on the selected solver.

```{figure} images/cpd.svg
:alt: A tensor equals a sum of outer products, with each rank-one term formed by one vector per mode.

A third-order CPD: each column index identifies one term, and the terms are added together.
```

## 3. Reconstruct and validate

```python
T_approx = tfx.cpd2tens(factors)
error = np.linalg.norm(T - T_approx) / np.linalg.norm(T)
print("Independent relative error:", error)
```

The reconstruction has the original shape. Numerical errors depend on the initialization and solver settings, and a low-rank model does not guarantee that every run recovers it exactly.

The relative Frobenius error is

$$
e = \frac{\|T-\widehat T\|_F}{\|T\|_F}.
$$

An error of $10^{-3}$ corresponds to a residual norm equal to 0.1% of the input norm. This is not a classification accuracy or a percentage of correctly reconstructed entries.

```{warning}
`cpd2tens` allocates a dense tensor. Use it only when the reconstruction fits comfortably in memory. For large sparse tensors, use `cpd2sparsetens` to evaluate selected coordinates and the residual routines described in the [sparse guide](sparse.md).
```

## 4. Interpret the factors

The r-th column of each factor matrix belongs to the same rank-one component. Scaling can be redistributed among these columns without changing the represented tensor, and all factors may be permuted by the same column permutation. Comparing raw factor entries is therefore not a reliable reconstruction test.

For nonzero factor columns, `normalize` extracts their scaling:

```python
weights, unit_factors = tfx.normalize([W.copy() for W in factors])
print(weights)
restored = tfx.denormalize(weights, unit_factors)
```

Copies are intentional: `normalize` modifies the arrays passed to it. The returned weights must be kept to reconstruct the original approximation; unit factors alone generally represent a different tensor.

## 5. Try the next experiment

- [Choose an algorithm and initialization](algorithms.md).
- [Control accuracy, runtime and compression](options.md).
- [Estimate rank and inspect convergence](diagnostics.md).
- [Work with sparse coordinates](sparse.md).

The repository's [first-steps notebook](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/1-first_steps.ipynb) also includes an explicit 2 × 2 × 2 tensor and factor visualization.
