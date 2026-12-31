# Tensor compression (MLSVD)

**Download runnable Python examples:** {download}`tfx_compression.py <scripts/tfx_compression.py>`

A central design principle of Tensor Fox is to reduce the size of the CPD optimization problem while controlling the approximation error introduced by compression. This is the role of the multilinear singular value decomposition.

```{figure} images/mlsvd.svg
:alt: A tensor compressed into a smaller core and uncompressed using the retained matrices.

The core is small, while the retained MLSVD factor matrices map it back to the original coordinates.
```

## Compute an MLSVD explicitly

The following example computes a compression and reconstructs its approximation. Use dense data of modest size for the reconstruction step.

```python
import numpy as np
import TensorFox as tfx

np.random.seed(7)
T, original = tfx.gen_rand_tensor([8, 9, 10], 2)
options = tfx.make_options()
options.num_threads = 1
options.display = 3

S, U, sigmas, compression_error = tfx.mlsvd(
    T, 2, options
)
print("Core:", S.shape)
print("MLSVD factor matrix shapes:", [A.shape for A in U])

T_approx = tfx.multilin_mult(U, tfx.unfold(S, 1), S.shape)
print("Relative compression error:",
      np.linalg.norm(T - T_approx) / np.linalg.norm(T))
```

The signature is `mlsvd(T, R, options=None, Tsize=None)`. Both `options` and `Tsize` are optional. If `options` is omitted or set to `None`, the default parameters from `make_options()` are used. For a compression with default settings, the call is simply:

```python
S, U, sigmas, compression_error = tfx.mlsvd(T, 2)
```

With the default `display=0`, the relative compression error is not computed and `compression_error` is `None` (unless compression is disabled). Pass custom options, as in the first example, to request the error or change the compression settings.

If `Tsize` is omitted or set to `None`, the Frobenius norm of the input tensor is computed internally: directly for dense tensors, from the nonzero values for in-memory sparse tensors, and in blocks for disk-backed sparse tensors. If the norm is already known, pass it as `Tsize=...` to avoid recomputing it, even when using default options. This is particularly useful when compressing the same large sparse tensor repeatedly.

```python
S, U, sigmas, compression_error = tfx.mlsvd(T, 2, Tsize=np.linalg.norm(T))
```

The returned quantities are the **core tensor** $\mathcal{S}$, the **MLSVD factor matrices** $\mathbf{U}^{(\ell)}$, the mode-wise singular-value arrays, and the relative compression error (computed when `display > 2` or `display < -1`). When compression is disabled for a dense tensor, the return values are the original tensor, `None`, `None` and `0.0`. A singular-value array may contain `NaN` when the corresponding mode is retained without computing its SVD. For sparse tensors, the compression error is evaluated from the input and core norms without reconstructing the tensor.

## What controls core size?

The implementation first chooses how many singular components to compute. With `svd_n_components=None`, a heuristic based on the tensor rank estimate, mode dimensions and order is used. The memory heuristic can reduce the initial dimensions when the dense core would be too large. Setting `svd_n_components` explicitly overrides that heuristic, subject to the unfolding dimensions and other limits.

`tol_mlsvd` then controls the truncation based on the available spectral information. For example, `clean_compression` compares the discarded fraction of squared singular-value energy with `tol_mlsvd / L`. This is not identical to imposing that value directly on the final relative Frobenius error. Approximate SVDs, component limits and memory-driven truncation also affect the achieved result.

`trunc_dims` can further restrict the core. A requested dimension cannot restore a singular vector already discarded or never computed.

```python
options.svd_n_components = 5
options.trunc_dims = [3, 4, 5]
S, U, sigmas, e = tfx.mlsvd(T, 2, options)
```

For dense input, `tol_mlsvd=-1` bypasses compression altogether. This is useful when the tensor already fits in RAM and you need to isolate the effect of the CPD solver. For sparse input, the library instead performs sparse compression with `tol_mlsvd=1e-16`. Setting `tol_mlsvd=0` disables energy-based truncation but does not remove the initial component limit or explicit truncation.

For the implicit-Gram sparse MLSVD, `mlsvd_shortcut='auto'` (default) can retain an entire eligible mode using an identity matrix instead of computing its singular vectors. This can reduce compression time, but may leave a larger core and returns `NaN` singular values for skipped modes. Use `mlsvd_shortcut=False` when spectral information and the usual truncation are required in every mode. See [The MLSVD shortcut](out_of_core.md#the-mlsvd-shortcut) for the automatic criteria.

## Why solving on the core works

Let $\widetilde{\mathbf{U}}^{(\ell)}$ be the retained MLSVD factor matrices, whose columns form orthonormal retained subspaces. Using the notation of Sections 2.1 and 4.1.1 of the thesis, define the truncated core

$$
\widetilde{\mathcal{S}}=((\widetilde{\mathbf{U}}^{(1)})^T,\ldots,(\widetilde{\mathbf{U}}^{(L)})^T)\cdot\mathcal{T}.
$$

Denote a rank-$R$ CPD approximation of this core by $\mathcal{S}_{\mathrm{CPD}}$. Its uncompression is $\widetilde{\mathcal{T}}=(\widetilde{\mathbf{U}}^{(1)},\ldots,\widetilde{\mathbf{U}}^{(L)})\cdot\mathcal{S}_{\mathrm{CPD}}$. In exact arithmetic

$$
\|\mathcal{T}-\widetilde{\mathcal{T}}\|^2=\|\mathcal{T}\|^2-\|\widetilde{\mathcal{S}}\|^2+\|\widetilde{\mathcal{S}}-\mathcal{S}_{\mathrm{CPD}}\|^2.
$$

The first difference is the energy lost by compression. The last term measures the error of the core CPD. This identity underlies the projected residual used for disk-backed tensors: it avoids reconstructing the dense input and can avoid a second full pass over the sparse entries. Subtracting nearly equal squared norms can lose numerical accuracy. A tiny residual estimated this way must be interpreted with care.

## Select the retained dimensions

- `test_truncation(T, trunc_list)` evaluates a list of candidate truncations for a dense tensor.
- `find_mlsvd(T, ...)` tests successive singular-component counts and returns the selected component count, error history, core tensor, MLSVD factor matrices and singular values.
- `multirank_approx(T, multi_rank, options)` returns a dense low-multilinear-rank approximation, not a CPD.

Example of a bounded component search:

```python
n, history, S, U, sigmas = tfx.find_mlsvd(
    T, options=tfx.make_options(), plot=False,
    trials=2, step=1, tol=1e-8, Rmax=8
)
```

The selection is numerical and heuristic. The relative error for the selected component count is `history[n - 1]`; entries corresponding to untested counts can be `NaN`. To compute a CPD from the selected core, set `tol_mlsvd=-1` and multiply each core CPD factor matrix by its corresponding MLSVD factor matrix.

See [Out-of-core computation](out_of_core.md) for how the same ideas apply when the coordinate data cannot fit in memory.
