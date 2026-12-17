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

For an existing `[data, idxs, dims]` with memory-mapped arrays, the following preserves the physical coordinate columns while reordering modes logically:

```python
T = [data, idxs, dims]  # dims: original dataset dimensions
Tsize = tfx.sparse_norm_out_of_core(data, idxs, dims)
T_sorted, ordering = tfx.sort_dims(T)
options = tfx.make_options()
options.display = 3
S, U, _, sigmas, e = tfx.mlsvd(
    T_sorted, Tsize, 5, options, ordering=ordering
)
```

The `ordering` argument is required for a memory-mapped sparse input. If no sorting is performed, use `np.arange(len(dims))`. When fitting the core separately, use the same rank, multiply each core CPD factor matrix $\mathbf{W}^{(\ell)}$ by its corresponding MLSVD factor matrix $\widetilde{\mathbf{U}}^{(\ell)}$, then restore the original mode order:

```python
core_options = tfx.make_options()
core_options.tol_mlsvd = -1
B, core_output = tfx.cpd(S, 5, core_options)
factors = tfx.unsort_dims([A @ C for A, C in zip(U, B)], ordering)
full_error = tfx.sparse_residual_out_of_core(
    data, idxs, dims, Tsize, factors
)
```

The explicit workflow is useful when reusing a compression, but `cpd` normally manages it for you. The full sparse residual routine includes implicit zeros. Projected residuals and Gram-based identities can lose relative precision close to an exact fit. Test small representative cases against a direct residual.

For an extended example and the associated dataset files, see the {doc}`disk-backed sparse tutorial <tutorials/12-sparse_tensors_on_disk>`.
