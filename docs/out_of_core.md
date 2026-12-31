# Out-of-core computation

**Download runnable Python examples:** {download}`tfx_out_of_core.py <scripts/tfx_out_of_core.py>`

Tensor Fox can process sparse tensors whose stored coordinates and values exceed available RAM. The disk-backed MLSVD avoids constructing enormous explicit unfoldings. It groups sparse fibers, applies implicit Gram matrix products, computes truncated subspaces and accumulates a dense compressed core using bounded blocks.

```{figure} images/out-of-core.svg
:alt: Disk-backed values and coordinates flow through external fiber grouping and implicit Gram products to an in-memory compressed core, then a CPD solver.

Disk-backed input does not imply that every intermediate result is stored on disk.
```

## Supported file inputs

| Format | Example passed to `cpd` | Index convention |
| --- | --- | --- |
| Separate NumPy files | `['data.npy', 'idxs.npy', 'dims.npy']` | Zero-based |
| Separate text files | `['data.txt', 'idxs.txt', 'dims.txt']` | Zero-based |
| Memory-mapped arrays | `[data, idxs, dims]` | Zero-based |
| Combined NumPy table | `['tensor.npy', dims, False]` | Set Boolean explicitly |
| Combined text table | `['tensor.tns', dims, True]` | Set Boolean explicitly |

Separate text files contain one value per line, one coordinate row per line, and the dimensions as whitespace-separated integers. Combined text rows contain $L$ coordinates followed by a value. No header is expected. Dimensions may be a list, array, tuple or a small text/NumPy file. File paths may be strings or `Path` objects.

## Example: use memory maps

The following creates a tiny example on disk to demonstrate the exact same interface used for large datasets. It uses a temporary directory and does not overwrite existing files.

```python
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
```

Passing the file paths lets Tensor Fox open and close the mappings that it owns. Alternatively, open the values and indices using `np.load(path, mmap_mode='r')` and pass those arrays directly. The caller is responsible for their lifetime. Reusing the mappings is useful for repeated decompositions of the same data. Memory mapping avoids reading the whole file at once, but accessed pages may be cached by the operating system.

## When out-of-core computation is faster

The out-of-core MLSVD can outperform the in-memory MLSVD even when the sparse tensor fits entirely in RAM. This is a consequence of the different algorithms used to compute the truncated subspaces of the unfoldings.

The in-memory implementation explicitly constructs the Gram matrix $\mathbf{G}_\ell=\mathbf{T}_\ell\mathbf{T}_\ell^\top$. Let $f_{\ell j}$ denote the number of nonzero entries in column $j$ of the unfolding $\mathbf{T}_\ell$. The arithmetic cost of constructing the Gram matrix is

$$
\mathcal{O}\left(\sum_j f_{\ell j}^2\right).
$$

The out-of-core implementation avoids constructing the Gram matrix explicitly. Instead, it computes products of the form

$$
\mathbf{G}_\ell\mathbf{X}
=
\mathbf{T}_\ell(\mathbf{T}_\ell^\top\mathbf{X}).
$$

If $\mathbf{X}$ has $p$ columns and the tensor has $N$ nonzero entries, the arithmetic cost of each implicit Gram matrix product is $\mathcal{O}(Np)$.

Consequently, tensors with long, densely populated fibers can be particularly expensive to compress using the in-memory implementation, even when the resulting Gram matrices fit comfortably in RAM. In such cases, the out-of-core implementation may be substantially faster despite the additional costs of fiber sorting and disk access.

The tensor dimensions, order, number of nonzero entries and overall density are not sufficient to reliably predict this behavior, since the distribution of nonzero entries among fibers plays a fundamental role.

Therefore, available RAM should not be the only consideration when choosing between in-memory and out-of-core computation.

## The MLSVD shortcut

The option `mlsvd_shortcut` defaults to `'auto'`. It applies only to the implicit-Gram sparse MLSVD, including the out-of-core path and the fallback from conventional in-memory sparse compression. It does not change dense or conventional in-memory sparse MLSVD.

Let $c_\ell$ be the initial number of singular components requested in mode $\ell$, after the dimension limit and any memory-based reduction, but before spectral or explicit output truncation. A mode is eligible when $c_\ell=I_\ell$ and `trunc_dims` does not request a smaller dimension.

| Value | Behavior |
| --- | --- |
| `'auto'` (default) | Select eligible modes independently using the criteria below. |
| `True` | Use the shortcut for every eligible mode. |
| `False` | Disable the shortcut and perform the usual spectral decomposition and truncation. |

For an eligible mode, let $N$ denote the number of nonzero entries. The estimated arithmetic cost of the implicit Gram products that would be avoided is

$$
G_\ell=4NI_\ell q_\ell,
\qquad
q_\ell=\begin{cases}
4 & NI_\ell+I_\ell^3<10^{10},\\
3 & \text{otherwise}.
\end{cases}
$$

This estimate assumes all rows are active and counts approximately $4NI_\ell$ FLOPs per product. The dimensional criterion compares the mode dimension with the geometric mean of the other initial component counts:

$$
\gamma_\ell=\frac{I_\ell}{\left(\prod_{j\ne\ell}c_j\right)^{1/(L-1)}}.
$$

With `'auto'`, the shortcut is enabled for an eligible mode if

$$
G_\ell>10^{12}\quad\text{or}\quad\gamma_\ell<0.5.
$$

The decision is made before fiber sorting using only metadata and initial component counts, without scanning the tensor or estimating numerical ranks. The dimensional comparison is evaluated with the equivalent integer inequality $(2I_\ell)^{L-1}<\prod_{j\ne\ell}c_j$.

For a skipped mode, the MLSVD factor matrix is replaced by the identity, fiber sorting and spectral truncation are skipped, and the corresponding singular values are returned as `NaN`. This preserves the entire original mode space, and can also accelerate sparse multilinear multiplication. However, it may miss opportunities to reduce the core dimensions and increase subsequent CPD costs. The result is an orthogonal Tucker decomposition, not necessarily a genuine MLSVD. The automatic criteria are heuristic and do not guarantee a speedup.

```python
options = tfx.make_options()
options.mlsvd_shortcut = 'auto'  # Default
# options.mlsvd_shortcut = True   # Skip every eligible mode
# options.mlsvd_shortcut = False  # Compute the spectrum of every mode
```

Use `False` when singular values or the usual spectral truncation are required for every mode, including when using `find_mlsvd` to investigate spectral compression. For a reproducible benchmark, record the selected policy explicitly.

## Memory, disk and performance planning

For a rank-$R$ CPD and retained mode dimensions $\widetilde R_\ell$, two essential in-memory storage costs in double precision are approximately

$$
8\prod_\ell \widetilde R_\ell\ \text{bytes (dense core)},\qquad
8R\sum_\ell I_\ell\ \text{bytes (final factors)}.
$$

MLSVD factor matrices, linear-solver workspaces, sorted sparse buffers, other intermediates and the Python runtime require additional memory. The MLSVD factor matrices $\widetilde{\mathbf{U}}^{(\ell)}\in\mathbb R^{I_\ell\times\widetilde R_\ell}$ alone require approximately $8\sum_\ell I_\ell \widetilde R_\ell$ bytes. These are representation-size estimates, not upper bounds on peak RAM.

- Choose a writable `out_of_core_tempdir` with sufficient free space for temporary conversions and external sorting. A fast SSD is preferable.
- Use `.npy` coordinate files for repeated runs. Text conversion and parsing can dominate runtime.
- Inspect the retained core shape and memory use. Reducing retained dimensions trades accuracy for lower memory and compute cost.
- Avoid constructing a full dense reconstruction, dense unfolding or dense rank-one terms of a huge tensor.

`profile=True` prints stage timings and resident memory readings. A single RSS sample is not a peak-memory measurement. The default memory heuristic is a practical safeguard rather than a guarantee that all allocations will fit.

## Sampling a large coordinate file

`sample_sparse_tensor` reads sparse text or GZIP input sequentially, optionally uses parallel GZIP decompression, and writes separate NumPy values and coordinates. The sample is approximately evenly spaced in file order, with randomized deviations. It is not a simple uniform random sample without replacement and can inherit ordering bias from the source.

Example for a downloaded one-based `.tns.gz` file (replace the filename and shape with the actual dataset):

```python
import numpy as np
import TensorFox as tfx

tfx.sample_sparse_tensor(
    source_file='dataset.tns.gz',
    output_file='samples/subset.tns',
    n_lines=1000,
    one_based=True,
    save_text=False,
    threads=4,
)
data = np.load('samples/subset_data.npy', mmap_mode='r')
idxs = np.load('samples/subset_idxs.npy', mmap_mode='r')
```

Supply the original dimensions from the dataset metadata, not merely the maxima of the sampled coordinates. The sample has a different tensor from the original: unselected entries are treated as zero in the sample, so do not claim a fit to the full original tensor. `save_text=False` means the requested `.tns` output itself is not written. Its stem names the two NumPy files. Supply `total_lines` only if the entry count is known under the same comment/blank-line policy. For large coordinates choose an adequate integer dtype via `int_type`.

## Advanced: explicit disk-backed MLSVD

For an existing `[data, idxs, dims]` with memory-mapped arrays, compute the MLSVD as follows:

```python
T = [data, idxs, dims]  # dims: original dataset dimensions
Tsize = tfx.sparse_norm_out_of_core(data, idxs, dims)
options = tfx.make_options()
options.display = 3
S, U, sigmas, e = tfx.mlsvd(T, 5, options, Tsize=Tsize)
```

Both `options` and `Tsize` are optional. Calling `tfx.mlsvd(T, 5)` uses the default options and computes the Frobenius norm internally using a blockwise scan. A previously computed norm can also be supplied without custom options by calling `tfx.mlsvd(T, 5, Tsize=Tsize)`. Here we set `display=3` to obtain the relative compression error and pass the norm explicitly so that the subsequent full residual evaluation can reuse it. With the default `display=0`, the returned relative compression error is `None`.

When fitting the core separately, multiply each core CPD factor matrix $\mathbf{W}^{(\ell)}$ by its corresponding MLSVD factor matrix $\widetilde{\mathbf{U}}^{(\ell)}$:

```python
core_options = tfx.make_options()
core_options.tol_mlsvd = -1
B, core_output = tfx.cpd(S, 5, core_options)
factors = [A @ C for A, C in zip(U, B)]
full_error = tfx.sparse_residual_out_of_core(
    data, idxs, dims, Tsize, factors
)
```

The explicit workflow is useful when reusing a compression, but `cpd` normally manages it for you. The full sparse residual routine includes implicit zeros. Projected residuals and Gram-based identities can lose relative precision close to an exact fit. Test small representative cases against a direct residual.

For an extended example and the associated dataset files, see the {doc}`disk-backed sparse tutorial <tutorials/12-sparse_tensors_on_disk>`.
