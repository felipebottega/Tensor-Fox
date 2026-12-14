# Rank, error and conditioning

**Download runnable Python examples:** {download}`tfx_rank_and_bound.py <scripts/tfx_rank_and_bound.py>`

A CPD should be assessed by its reconstruction error, numerical stability and usefulness for the application. This chapter separates quantities that are sometimes confused: the chosen CP rank, the best residual observed, a lower bound on the achievable residual, and the error in the recovered components.

## Inspect a solver run

For dGN and ALS, the object returned by `cpd` contains:

| Attribute | Interpretation |
| --- | --- |
| `rel_error` | Final full relative Frobenius residual. |
| `accuracy` | `max(0, 100 * (1 - rel_error))`; a reconstruction score, not a classification metric. |
| `num_steps` | Number of iterations counted by the implementation. |
| `errors` | Two arrays: main and refinement iteration histories. These need not equal the full final error if compression was used. |
| `step_sizes` | Norms of the parameter steps. |
| `improv` | Changes in the iterative residual. |
| `gradients` | Gradient-norm history where available. |
| `stop` | Termination codes for main and refinement stages. |
| `init_factors` | Starting factors in the solver's working coordinates. |
| `options` | Options associated with the computation. |
| `conditioning` | Optional condition-related diagnostics. |

The TT-CPD output instead aggregates the core solves in `cpd_output` and exposes `rel_error`, `accuracy`, `num_steps` and `options`. It does not expose all dGN history attributes at the top level.

### Plot the iteration history

After a dGN run from the [quickstart](quickstart.md):

```python
import matplotlib.pyplot as plt
import numpy as np

errors = np.asarray(output.errors[0])
iterations = np.arange(1, errors.size + 1)
mask = np.isfinite(errors) & (errors > 0)
plt.semilogy(iterations[mask], errors[mask], marker='.')
plt.xlabel('Iteration')
plt.ylabel('Solver relative error')
plt.grid(alpha=0.25)
plt.show()

output.stop_msg()
```

Zero residuals cannot be plotted on a logarithmic scale. The histories record iterates, while the solver can retain its best factors rather than the last iterate; inspect `output.rel_error` for the final model. Nonmonotone progress is possible.

### Stopping codes

The main-stage stop codes reported by `stop_msg()` are:

| Code | Reason |
| ---: | --- |
| 0 | Relative error small enough |
| 1 | Step small enough |
| 2 | Improvement small enough |
| 3 | Gradient small enough |
| 4 | Average error increased |
| 5 | Iteration limit reached |
| 6 | Divergence detected |
| 7 | Average improvement too small relative to the average error |
| 8 | No refinement performed (refinement stage only) |

A stopping condition is not a certificate of a global optimum.

## Estimate CP rank

The `find_rank` routine tries increasing ranks, retaining the best residual from repeated fits at each tested rank. It may stop early based on the requested threshold or changes in the error curve.

```python
import TensorFox as tfx
import numpy as np

np.random.seed(7)
T, _ = tfx.gen_rand_tensor([8, 9, 10], 2)
options = tfx.make_options()
options.num_threads = 1
rank, errors = tfx.find_rank(
    T, options=options, plot=False, trials=3,
    step=1, tol=1e-8, Rmax=4
)
print(rank, errors)
```

The error array is indexed by rank minus one; skipped ranks can be `NaN`. Set a practical `Rmax` for large tensors. The default theoretical search limit can be very large. For file-backed input, use the standard sparse representation with memory-mapped arrays instead of passing a combined coordinate-value file directly to `find_rank`.

```{important}
Rank estimation is heuristic. A large error may indicate a poor local solution rather than insufficient rank. A tiny error can be compatible with border rank, measurement noise, or finite precision. Exact rank determination requires additional mathematical arguments.
```

## A lower bound on achievable CPD error

Every rank-$R$ CP model has matrix rank at most $R$ in each unfolding. By the Eckart–Young theorem, the optimal rank-$R$ matrix approximation to the mode-$\ell$ unfolding has residual norm equal to the square root of its discarded singular-value energy. Consequently, for nonzero $T$,

$$
b_R=\max_{1\le\ell\le L}\frac{\left(\sum_{j>R}\sigma_j(T_{(\ell)})^2\right)^{1/2}}{\|T\|_F}
\le \inf_{\operatorname{rank}_{CP}(X)\le R}\frac{\|T-X\|_F}{\|T\|_F}.
$$

This is a lower bound, not the exact minimum CPD error in general. The maximum of the individual unfolding bounds is valid; adding them would not generally be valid.

`cpd_error_lower_bound` computes this bound for a dense tensor using the Gram matrices of the unfoldings (up to floating-point error):

```python
bound, mode_bounds = tfx.cpd_error_lower_bound(T, 1)
print("Lower bound:", bound)
print("Per-mode bounds:", mode_bounds)
```

If a computed approximation has error $e_R$ then, in exact arithmetic, the unknown infimum lies in $[b_R,e_R]$. A small gap means the residual is close to the best possible residual at that rank, even if the factors are not uniquely determined. A zero bound does **not** prove that the CP rank is at most $R$.

The routine allocates dense unfolding/Gram intermediates; do not call it blindly on a huge tensor. For an MLSVD run, Tensor Fox also offers `estimate_cpd_error(Tsize, sigmas, R, dims)`, which reuses computed singular values. With sequential compression or approximate SVD this is only an estimate, not a rigorous lower bound on the original tensor. Numerical cancellation can affect estimates near the square root of machine precision.

## Repeated runs and conditioning

`stats(T, R, options, num_samples=...)` returns three arrays: times, step counts and relative errors. Repeatability requires controlled seeds and comparable numerical environments. It is good practice to examine median and quantiles, not just the best run.

`cond(factors)` evaluates a geometric CPD condition number. A large condition number indicates that small tensor perturbations can cause large changes in the recovered rank-one terms; it is a local sensitivity measure. It can be expensive and allocate large arrays.

If you know the original factors of a synthetic example, `forward_error(original_factors, factors)` compares the rank-one terms after a greedy matching of components. It returns a term-distance estimate, reordered factors and permutation indices; it is not an exact global assignment algorithm. It constructs dense rank-one terms, so restrict it to small problems. A small tensor residual does not imply small component error for an ill-conditioned decomposition.

See the [statistics and rank notebook](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/6-statistics_and_rank_estimation.ipynb) and [condition number notebook](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/10-condition_number.ipynb) for additional demonstrations.
