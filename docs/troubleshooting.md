# Troubleshooting

## Installation or import fails

Verify the interpreter used to install Tensor Fox and the interpreter used to run it. In Python, print `tfx.__file__` and `tfx.__version__` after a successful import. Dependency wheels may not be available for every Python version and operating system. Try a clean Python 3.12 environment. If a notebook uses a different kernel, installing the package in another environment will not resolve its import error.

## The first run is slow

Numba JIT compilation is the most common reason for a large difference between the first and subsequent calls. Use `warmup` for the relevant tensor orders before benchmarking. Changing data type, layout or algorithm may still cause further compilation. Check BLAS and Numba thread counts. More threads are not automatically faster for small problems.

## The solver stops before reaching the requested tolerance

Inspect `output.rel_error`, `output.stop` and the error history (for dGN/ALS). A step-size, improvement, gradient or iteration-limit criterion can stop the method before `tol` is satisfied. Try several initializations, check the compression error, compare the unfolding lower bound with the observed residual, and adjust the relevant iteration and stopping controls. Do not assume that a solver failure proves the chosen rank is too small.

## The estimated rank varies between runs

This is expected for a nonconvex solver. Use bounded rank searches, repeated starts and a threshold appropriate to the noise level. Near-degenerate decompositions and border rank can complicate interpretation. The [diagnostics guide](diagnostics.md) explains the distinction between a numerical estimate and a proof of rank.

## Tensor dimensions or rank are rejected

`cpd` accepts tensors of order 3 through 12, with a positive Python integer rank. For a third-order tensor of shape `(m,n,p)`, the implementation requires `R <= min(m*n, m*p, n*p)`. For CPD-TTD, ranks larger than the smallest mode dimension are discouraged for higher-order tensors. Check that all matrices in an explicitly supplied initialization have shapes `(I_l,R)` in the original axis order. If symmetry is requested, check that the mathematical data are symmetric and all mode dimensions are equal.

## Sparse input fails or consumes too much RAM

Check the input contract: one unique zero-based integer coordinate row per stored value in standard sparse format, positive dimensions, finite values. In coordinate-value format, set the Boolean indexing convention correctly. Do not use a dense array merely to convert a very large sparse dataset. Prefer memory-mapped `.npy` files and an adequate `out_of_core_tempdir`. Sparse compression cannot be disabled. A large core or factor matrices can still exhaust RAM. The [out-of-core guide](out_of_core.md) includes memory estimates and temporary-file planning.

## Sparse and dense errors differ near zero

Sparse full residual formulas subtract terms of similar magnitude. This can lose precision. In particular, a result close to zero can be affected by cancellation. The relative residual at only observed nonzero coordinates is a different metric and may underestimate the full residual. For a small tensor, compare the reported error with `np.linalg.norm(T - tfx.cpd2tens(factors)) / np.linalg.norm(T)`. All these relative-error formulas assume a nonzero input norm.

## A reconstructed tensor is too large

Keep the factorized representation. Use `cpd2sparsetens` for selected coordinates, or compute the application-specific contraction on the factors directly. Avoid `cpd2tens`, `sparse2dense`, full dense unfoldings and `rank1_terms_list` for enormous tensors. Compression of the input does not make dense reconstruction of its original shape cheap.

## Report a reproducible problem

Open an issue on [GitHub](https://github.com/felipebottega/Tensor-Fox/issues) and include the Tensor Fox version, OS, Python/NumPy/SciPy/Numba versions, tensor shape, storage type, tensor rank, options, thread counts and the full traceback. A small synthetic reproducer is much more useful than a large private dataset. For numerical issues, state the error metric and whether the approximation was checked independently.
