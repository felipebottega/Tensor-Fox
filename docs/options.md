# Solver options

`make_options()` returns an object containing the defaults. Change only the attributes you need. A class or another object with the relevant attributes is also accepted. A plain dictionary is not the documented interface.

```python
import TensorFox as tfx

options = tfx.make_options()
options.maxiter = 500
options.tol = 1e-10
options.tol_step = 1e-10
options.tol_improv = 1e-10
options.tol_grad = 1e-10
options.num_threads = 1
```

The settings above illustrate more demanding stopping thresholds, not a universal recommended configuration. Tighter tolerances do not guarantee a smaller residual and can increase runtime.

## Main solver and stopping criteria

| Attribute | Default | Meaning |
| --- | --- | --- |
| `method` | `'dGN'` | Outer solver: `'dGN'`, `'als'`, or `'ttcpd'`. |
| `maxiter` | `200` | Maximum iterations for the outer iterative solver. |
| `tol` | `1e-16` | Relative residual stopping threshold. |
| `tol_step` | `1e-6` | Threshold for the relative parameter step in dGN or absolute parameter step in ALS. |
| `tol_improv` | `1e-6` | Threshold for change in the error. |
| `tol_grad` | `1e-6` | Gradient-norm threshold in dGN; a residual-change/step-size proxy is used in ALS. |
| `tol_jump` | `10` | Controls rejection of steps with excessive residual growth and use of fallback steps. |
| `small_cpd_threshold` | `1000` | Maximum working parameter count for the small-problem dGN tolerance override; use `0` to disable it. |
| `initialization` | `'random'` | Also accepts `'smart'`, `'smart_random'` or a list of initial CPD factor matrices. |

A solver may stop even if the target relative error is not attained, for instance because an improvement threshold is met or the iteration limit is reached. Do not interpret `tol` as an accuracy guarantee. For small dGN problems with $R\sum_\ell \widetilde R_\ell$ at most `small_cpd_threshold` (default 1000) in the working (possibly compressed) space, the implementation sets the residual tolerance to `1e-16` and the step, improvement and gradient tolerances to zero. Set `small_cpd_threshold=0` to disable this override. Check the actual residual rather than assuming that the supplied tolerances are always used unchanged.

User-defined initial factor matrices must match the original input dimensions. `output.init_factors` instead stores the solver initialization in its working space; do not reuse those matrices directly for the original tensor if it was compressed.

## Inner solver (dGN)

| Attribute | Default | Meaning |
| --- | --- | --- |
| `inner_method` | `'cg'` | `'cg'`, `'cg_static'`, `'direct'`, `'als'`, or a sequence of such methods. |
| `cg_maxiter` | `100` | Fixed CG iteration limit for `'cg_static'`. |
| `cg_factor` | `1` | Multiplier for the adaptive iteration budget of `'cg'`. |
| `cg_tol` | `1e-16` | CG residual threshold. |
| `init_damp` | `1` | Initial damping scale. A list can prescribe damping values. |

The adaptive CG iteration limit depends on the outer iteration and includes a randomized component. For controlled experiments, a static iteration budget is convenient. Direct solves may be useful for small problems, but the explicit matrix storage becomes expensive as rank and dimensions increase.

```python
options.inner_method = 'cg_static'
options.cg_maxiter = 100
# Alternative: choose a sequence. The last entry is reused if needed.
options.inner_method = ['cg', 'cg', 'direct']
```

## Compression

| Attribute | Default | Meaning |
| --- | --- | --- |
| `mlsvd_method` | `'seq'` | Sequentially truncated MLSVD. Use `'classic'` for dense mode-by-mode SVD. Sparse input uses the sparse path. |
| `tol_mlsvd` | `1e-16` | Controls retained singular components. `0` disables energy-based truncation; `-1` disables dense compression. A two-element list specifies tolerances for order greater than 3 and order at most 3, respectively. |
| `trunc_dims` | `0` | Automatic core dimensions, or a list of upper truncation dimensions per mode. |
| `svd_n_components` | `None` | Override the number of singular components requested in each mode. |
| `mlsvd_shortcut` | `'auto'` | Select identity matrices for eligible modes in the implicit-Gram sparse MLSVD. `True` enables the shortcut for all eligible modes; `False` disables it. |
| `refine` | `False` | Optional second optimization in the original dense space. Disabled for sparse and CPD-TTD. |

See [Tensor compression](compression.md) for the interaction between singular-component limits and truncation. Setting a tiny `tol_mlsvd` alone cannot recover components that were never computed. Sparse compression is mandatory, even if `tol_mlsvd=-1` is requested.

The shortcut applies only to the implicit-Gram sparse MLSVD (including the out-of-core path and the in-memory fallback). It may skip fiber sorting and spectral decomposition, but may also miss further compression. See [The MLSVD shortcut](out_of_core.md#the-mlsvd-shortcut) for the eligibility conditions, automatic criteria and implications for the singular values.

## CPD-TTD parameters

| Attribute | Default | Meaning |
| --- | --- | --- |
| `trials` | `30` | Maximum attempts for relevant third-order core fits. |
| `epochs` | `1` | Number of CPD-TTD cycles. |
| `bi_method_parameters` | `['als', 500, 1e-6]` | Method, iteration budget and tolerance for core fits with one fixed factor. |

You may also set `bi_method`, `bi_method_maxiter` and `bi_method_tol` independently. They override the corresponding entries in `bi_method_parameters`. Other supported `bi_method` choices include `'cg'`, `'cg_static'` and `'direct'`.

## Diagnostics, resources and constraints

| Attribute | Default | Meaning |
| --- | --- | --- |
| `display` | `0` | Controls progress and diagnostic output. |
| `profile` | `False` | Prints stage timings and memory information. |
| `num_threads` | `None` | Numba thread count. The default uses the configured maximum for dense input and up to two fewer for sparse input. |
| `out_of_core_tempdir` | Current working directory | Directory for temporary sparse conversion and sorting. |
| `symm` | `False` | Requests symmetry for a tensor with equal mode dimensions. |
| `factors_norm` | `0` | No fixed factor-matrix norm. A positive value requests a norm constraint. |
| `conditioning` | `[]` | Storage for conditioning diagnostics when the relevant display mode is used. |

`display=1` provides a practical overview, `display=2` shows more iteration information, and `display=3` and above may compute additional expensive quantities. Negative display levels are useful in CPD-TTD. The core diagnostics can be costly. `display=4` can collect condition-related information in dGN. Avoid diagnostic overhead when measuring performance.

Use symmetry and norm constraints only when they match your mathematical model. Equal mode dimensions alone do not establish symmetry.

## Recommended experimentation order

1. Start with the defaults and inspect the achieved error.
2. Repeat with multiple starts, preferably recording the seed, rank and runtime.
3. Check compression error and the lower bound from the unfoldings.
4. Adjust iteration/tolerance budgets or compare inner solvers.
5. Test alternative outer methods and only then introduce extra constraints.

A compact reproducible record includes `tfx.__version__`, the tensor shape and type, the rank, the options, BLAS backend and thread counts. See [Diagnostics](diagnostics.md) and [Benchmarks](benchmarks.md).
