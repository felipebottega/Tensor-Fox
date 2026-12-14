# API guide

The generated {doc}`API reference <api/modules>` contains the current signatures and docstrings extracted from the code. This page is a map of the package intended to help users find the appropriate entry point without navigating every low-level routine.

## Common tasks

| Task | Function |
| --- | --- |
| Fit a rank-R model | {py:func}`~TensorFox.TensorFox.cpd` |
| Construct default solver options | {py:func}`~TensorFox.Auxiliar.make_options` |
| Reconstruct a dense tensor | {py:func}`~TensorFox.Conversion.cpd2tens` |
| Evaluate selected coordinates | {py:func}`~TensorFox.Conversion.cpd2sparsetens` |
| Normalize factor columns | {py:func}`~TensorFox.Conversion.normalize` |
| Estimate CP rank | {py:func}`~TensorFox.TensorFox.find_rank` |
| Select MLSVD components | {py:func}`~TensorFox.TensorFox.find_mlsvd` |
| Explicit tensor compression | {py:func}`~TensorFox.Compression.mlsvd` |
| Compute a dense unfolding bound | {py:func}`~TensorFox.MultilinearAlgebra.cpd_error_lower_bound` |
| Repeat CPD trials | {py:func}`~TensorFox.TensorFox.stats` |
| Prepare the JIT kernels | {py:func}`~TensorFox.TensorFox.warmup` |
| Sample a sparse text/GZIP dataset | {py:func}`~TensorFox.Conversion.sample_sparse_tensor` |
| Evaluate full disk-backed sparse error | {py:func}`~TensorFox.Auxiliar.sparse_residual_out_of_core` |

Most of the numerical routines above are available from `import TensorFox as tfx`. The learning routines live in `TensorFox.TensorLearning`.

## Package organization

| Module | Responsibility |
| --- | --- |
| {py:mod}`TensorFox.TensorFox` | Public CPD interface, rank and component searches, statistics and TT-CPD orchestration. |
| {py:mod}`TensorFox.Auxiliar` | Default options, mode ordering, output objects, random tensor generators, sparse norms and residuals. |
| {py:mod}`TensorFox.Compression` | MLSVD, randomized SVD, implicit sparse Gram methods, rank and memory heuristics. |
| {py:mod}`TensorFox.Conversion` | Dense/sparse conversions, unfoldings, scaling, file loading and sampling. |
| {py:mod}`TensorFox.MultilinearAlgebra` | Tensor products, multilinear multiplication, error bounds and conditioning. |
| {py:mod}`TensorFox.GaussNewton` | Damped Gauss–Newton, CG, damping, direct solves and dogleg steps. |
| {py:mod}`TensorFox.Alternating_Least_Squares` | ALS solver and iteration kernels. |
| {py:mod}`TensorFox.Initialization` | Random, structured and user-supplied starts. |
| {py:mod}`TensorFox.Critical` | Numba kernels, sparse fiber grouping and external sorting. |
| {py:mod}`TensorFox.Display` | Plots, visualization and experiment reporting. |
| {py:mod}`TensorFox.TensorLearning` | CPD- and MLSVD-based classification models. |

Low-level routines may take preallocated output arrays or require specific layouts and internal state. Prefer the high-level functions unless you have a reason to work directly with intermediate kernels. The generated reference documents internals too; inclusion in the reference is not a guarantee of a stable high-level interface.

## Generated reference

Open the {doc}`complete API reference <api/modules>` to browse functions by module, use the search box to locate a name, or consult the {ref}`general index <genindex>`. Each documented function includes its signature and a source link when available.

The API pages are regenerated during each documentation build. Changes to user guides belong in `docs/`; changes to API descriptions belong in the Python docstrings.
