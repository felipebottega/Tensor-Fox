# Tensor Fox tests

Run these tests in an environment with Tensor Fox installed (the suite targets version 2.9.1). The runner uses Python's standard `unittest` module and returns exit status 1 if any test fails. It prints the version and path of the imported package to help avoid testing an unintended installation.

```sh
python make_tests.py
```

Numba JIT is enabled by default. The first run includes compilation. BLAS and most Numba tests use one thread. The parallel kernel tests temporarily use two Numba threads, when available. The initial compilation is included in the run; no absolute timing thresholds are used. Test data is either generated with fixed seeds or loaded from the three original `.npy` fixture files. All generated files are placed in temporary directories, and the original fixture files are not modified.

The command runs the entire suite in one pass. Failures and errors are reported individually, and do not prevent the remaining tests from running.

## Coverage

| Module | Tests |
| --- | --- |
| `simple_tensor_cpd_options.py` | Dense CPD, solver and initialization options, compression, refinement, best versus last iteration, reconstruction count, singleton modes and noncontiguous input |
| `tensor_train_cpd.py` | Third- and fourth-order Tensor Train CPD, intermediate compression and multiple epochs |
| `condition_number.py` | Geometric condition number, forward error, component scaling and permutation, independent orthonormal tangent bases |
| `sparse_tensors.py` | All documented sparse input representations, in-memory and out-of-core paths, mode ordering, orders 3 through 12, rank-two higher-order tensors, external merge, sparse fallback, temporary file and mapping ownership |
| `core_solver_tests.py` | dGN gradient and matrix-free Gauss-Newton products against an independent Jacobian for every supported order, regularized CG against a dense linear solve, DogLeg steps, rank-two CPD for all orders with and without compression, noisy and nearly collinear factors at different scales, rank-eight compression and refinement, TT cores and TT error for all orders, and TTCPD with dGN inner solves at high orders |
| `compression_core_tests.py` | Dense MLSVD subspaces and core against independent NumPy SVDs, default MLSVD options with automatic or explicit norms for all supported tensor storage formats, implicit Gram products with long fibers and reordered modes, blocked sparse contractions, stable large-path smart initialization sorting, merged rank-one fibers, high-order disk-backed dGN, parallel CSR Gram products, and a huge logical sparse tensor without dense materialization |
| `regression_tests.py` | Blocked CPD error, mixed dtypes and memory layouts, foldback, CPD error bounds, option preservation, ALS best factors, memory heuristic, sparse norm, optional MLSVD norm, projected and asymmetric truncation, implicit zeros, strided mappings, invalid inputs, GZIP sampling and PCA energy retention |

Errors are checked against an independent NumPy reference based on outer products. Solver accuracy is assessed using numerical tolerances, not equality of individual factor matrices or an exact iteration count. Sparse residuals near zero permit an absolute tolerance of `5e-8` to account for cancellation in the squared-norm formula. Mocked memory limits force the fallback and multiple-run external sorting paths without exhausting RAM. The external sort test requires `zstandard`, accounts for the codec context budget, and runs the actual stable merge with both RAM and compressed-disk final storage. It also checks indexed windows (including backward and cross-frame reads), implicit Gram products, retained-fiber core contractions, and cleanup. The blocked contraction test uses the unified out-of-core routine for every tested order, including order 3. Mocked iteration histories make best-versus-last regressions deterministic.

The dense foldback test covers every mode for orders 3 through 12 using an independent unfolding reference, and calls the actual unfolding kernels for representative orders 3 and 4. The sparse integration tests exercise every supported order. The extended tests exercise important optimized paths and a sparse tensor with over 6 trillion logical entries (8 nonzeros), without allocating a dense copy. This tests correctness and large logical dimensions, not sustained throughput or peak RAM for billions of nonzeros. The parallel CSR test uses 60,000 nonzeros; the large-path sorting test lowers its dispatch threshold to exercise the actual optimized implementation without allocating a massive tensor.

The suite contains 54 test methods, with additional parametrized subtests. It does not require support for `maxiter=0` or a per-call seed in the internal randomized SVD routine. The PCA regression is part of the regular suite.

Test output displays the short test method name. Tests spanning multiple tensor orders print an indented `L=...` line before starting each order, flush the output immediately, and report its status after all variations finish. Detailed failure tracebacks and subtest parameters remain available.
