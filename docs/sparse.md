# Sparse tensors

**Download runnable Python examples:** {download}`tfx_sparse.py <scripts/tfx_sparse.py>`

A sparse tensor contains many zero entries. Instead of allocating all entries, Tensor Fox stores the values and coordinates of its nonzeros. It supports tensors with large logical shapes as long as the working storage required by the compression and factorization remains feasible.

## The coordinate representation

The standard in-memory representation is a Python list `[data, idxs, dims]`:

| Object | Shape | Contents |
| --- | --- | --- |
| `data` | `(nnz,)` | Finite numerical values. |
| `idxs` | `(nnz, L)` | Integer, zero-based coordinates. |
| `dims` | `(L,)` | Positive integer dimensions, including trailing all-zero regions. |

Coordinates must be unique and within the declared dimensions. The arrays need not contain entries in a particular sorted order. Missing coordinates represent **zeros**, not missing observations. Tensor Fox does not interpret this format as a masked or weighted tensor completion problem.

```{figure} images/sparse.svg
:alt: Sparse tensor coordinates with a values array, coordinate matrix and shape vector.

The coordinate rows determine where each stored value belongs. All other entries are zero.
```

## A complete small example

```python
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
```

For an already sparse dataset, construct `data`, `idxs` and `dims` directly instead of calling `dense2sparse`, which requires a dense input.

## Coordinate-value tables

A combined table with $L+1$ columns is also accepted. Its first $L$ columns contain coordinates and the last column contains values. The third element of the input list is a Boolean indicating whether coordinates start at 1:

```python
entries = np.array([[1, 2, 3, 3.0], [3, 4, 5, 2.0]])
factors, output = tfx.cpd([entries, [4, 5, 6], True], 2, options)
```

Use `False` for zero-based coordinates. A combined floating-point table is convenient for small examples. Separate integer coordinate arrays are preferable for very large integer coordinates, because floating-point numbers cannot represent all large integers exactly.

## Evaluate the result without reconstructing the tensor

```python
values_approx = tfx.cpd2sparsetens(factors, idxs, dims)
print(values_approx)
print("Full relative error:", output.rel_error)
```

`cpd2sparsetens` evaluates the CPD at the specified coordinates. The relative error computed only on nonzero entries is not the full CPD error, since the approximation may also be nonzero at omitted entries. For a nonzero sparse tensor and its CPD factor matrices in the same mode order, the full error can also be evaluated with:

```python
full_error = tfx.sparse_cpd_error(
    data, idxs, dims, np.linalg.norm(data), factors
)
```

The squared full residual can be evaluated using the identity

$$
\|\mathcal{T}-\widetilde{\mathcal{T}}\|^2=\|\mathcal{T}\|^2+\|\widetilde{\mathcal{T}}\|^2-2\langle \mathcal{T},\widetilde{\mathcal{T}}\rangle.
$$

For a CPD, $\|\widetilde{\mathcal{T}}\|^2$ is the sum of the entries of the elementwise product of all factor Gram matrices. The inner product uses only the stored entries of $\mathcal{T}$. This avoids a dense reconstruction, although near-zero squared residuals can suffer cancellation.

## Choose the storage strategy

When coordinate arrays and intermediate sparse structures fit in RAM, the in-memory route is convenient. If sparse unfoldings fail because of their dimensions or memory requirements, Tensor Fox may switch to its implicit-Gram MLSVD path while retaining the input in RAM.

When the coordinate data itself is too large for RAM, store it in `.npy` files and use the [out-of-core guide](out_of_core.md). Do not use `sparse2dense` merely to inspect a large logical tensor.

The {doc}`sparse tensor notebook <tutorials/11-sparse_tensors>` gives a longer example, including explicit compression.
