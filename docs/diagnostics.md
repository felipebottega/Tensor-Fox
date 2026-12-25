# Rank, error and conditioning

**Download runnable Python examples:** {download}`tfx_rank_and_bound.py <scripts/tfx_rank_and_bound.py>`

A CPD should be assessed by its reconstruction error, numerical stability and usefulness for the application. This chapter separates quantities that are sometimes confused: the chosen rank $R$, the best residual observed, a lower bound on the achievable residual, and the error in the recovered components.

## Inspect a solver run

For dGN and ALS, the object returned by `cpd` contains:

| Attribute | Interpretation |
| --- | --- |
| `rel_error` | Final full relative Frobenius residual. |
| `accuracy` | `max(0, 100 * (1 - rel_error))`. A reconstruction score, not a classification metric. |
| `num_steps` | Number of iterations counted by the implementation. |
| `errors` | Two arrays: main and refinement iteration histories. These need not equal the full final error if compression was used. |
| `step_sizes` | Relative parameter-step norms for dGN; absolute parameter-step norms for ALS. |
| `improv` | Absolute changes in the iterative relative residual (after the first iteration). |
| `gradients` | Infinity norm of the gradient for dGN; a residual-change/step-size proxy for ALS. |
| `stop` | Termination codes for main and refinement stages. |
| `init_factors` | Starting factors in the solver's working coordinates; not directly reusable on the original input after compression. |
| `options` | Options associated with the computation. |
| `conditioning` | Optional condition-related diagnostics. |

The CPD-TTD output instead aggregates the core solves in `cpd_output` and exposes `rel_error`, `accuracy`, `num_steps` and `options`. It does not expose all dGN history attributes at the top level.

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

Zero residuals cannot be plotted on a logarithmic scale. The histories record iterates, while the solver can retain its best factors rather than the last iterate. Inspect `output.rel_error` for the final model. Nonmonotone progress is possible.

### Stopping codes

The main-stage stop codes are:

| Code | Reason |
| ---: | --- |
| 0 | Relative error small enough |
| 1 | Step small enough |
| 2 | Improvement small enough |
| 3 | Gradient small enough |
| 4 | Decrease between successive average-error windows is at most `tol_improv` |
| 5 | Iteration limit reached |
| 6 | Divergence detected |
| 7 | Average absolute error change is less than `1e-3` times the recent average error |
| 8 | No refinement performed (refinement stage only) |

A stopping condition is not a certificate of a global optimum.

## Estimate the rank of a tensor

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

The error array is indexed by rank minus one. Skipped ranks can be `NaN`. Set a practical `Rmax` for large tensors. The default theoretical search limit can be very large. For file-backed input, use the standard sparse representation with memory-mapped arrays instead of passing a combined coordinate-value file directly to `find_rank`.

```{important}
Rank estimation is heuristic. A large error may indicate a poor local solution rather than insufficient rank. A tiny error can be compatible with border rank, measurement noise, or finite precision. Exact rank determination requires additional mathematical arguments.
```

## A lower bound on achievable CPD error

Every tensor of rank at most $R$ has matrix rank at most $R$ in each unfolding. By the Eckart-Young theorem, the optimal rank-$R$ matrix approximation to the mode-$\ell$ unfolding has residual norm equal to the square root of its discarded singular-value energy. Consequently, for nonzero $\mathcal{T}$,

$$
b_R=\max_{1\le\ell\le L}\frac{\left(\sum_{j>R}\sigma_j(\mathbf{T}_{(\ell)})^2\right)^{1/2}}{\|\mathcal{T}\|}
\le \inf_{\operatorname{rank}(\mathcal{X})\le R}\frac{\|\mathcal{T}-\mathcal{X}\|}{\|\mathcal{T}\|}.
$$

This is a lower bound, not the exact minimum CPD error in general. The maximum of the individual unfolding bounds is valid. Adding them would not generally be valid.

`cpd_error_lower_bound` computes this bound for a dense tensor using the Gram matrices of the unfoldings (up to floating-point error):

```python
bound, mode_bounds = tfx.cpd_error_lower_bound(T, 1)
print("Lower bound:", bound)
print("Per-mode bounds:", mode_bounds)
```

If a computed approximation has error $e_R$ then, in exact arithmetic, the unknown infimum lies in $[b_R,e_R]$. A small gap means the residual is close to the best possible residual at that rank, even if the factors are not uniquely determined. A zero bound does **not** prove that the rank of the tensor is at most $R$.

The routine allocates dense unfolding/Gram intermediates. Do not call it blindly on a huge tensor. For an MLSVD run, Tensor Fox also offers `estimate_cpd_error(Tsize, sigmas, R, dims)`, which reuses computed singular values. With sequential compression or approximate SVD this is only an estimate, not a rigorous lower bound on the original tensor. Modes with too few computed singular values or nonfinite leading singular values are skipped unless the requested rank already covers the full unfolding dimension. If no mode contributes, the estimate is `NaN`. Numerical cancellation can affect estimates near the square root of machine precision.

## Repeated runs and conditioning

`stats(T, R, options, num_samples=...)` returns three arrays: times, step counts and relative errors. Repeatability requires controlled seeds and comparable numerical environments. It is good practice to examine median and quantiles, not just the best run.

`cond(factors)` evaluates a geometric CPD condition number. A large condition number indicates that small tensor perturbations can cause large changes in the recovered rank-one terms. It is a local sensitivity measure. It can be expensive and allocate large arrays.

If you know the original factors of a synthetic example, `forward_error(original_factors, factors)` compares the rank-one terms after a greedy matching of components. It returns a term-distance estimate, reordered factors and permutation indices. It is not an exact global assignment algorithm. It constructs dense rank-one terms, so restrict it to small problems. A small tensor residual does not imply small component error for an ill-conditioned decomposition.

See the {doc}`statistics and rank notebook <tutorials/6-statistics_and_rank_estimation>` and {doc}`condition number notebook <tutorials/10-condition_number>` for additional demonstrations.
