# Benchmarks and performance

**Download runnable Python example:** {download}`tfx_benchmark.py <scripts/tfx_benchmark.py>`

This page reports the project's published comparison of **Tensor Fox 2.0.0** with the implementation associated with the 2019 thesis (called v1). It is not a new benchmark of version 2.3.0. Source: the [Performance section of the project README](https://github.com/felipebottega/Tensor-Fox/blob/master/README.md#L82) (tables supplied with this documentation's source snapshot).

## Experimental setup

- Intel Core i7-9700, 8 cores, 64 GB RAM.
- 30 CPD runs for each tensor, method and version. The reported error and time are medians.
- Default settings for each version apart from the chosen method. This is not an equal-achieved-accuracy experiment.
- For noisy swamp and bottleneck data, the fit is evaluated against the original noiseless tensor, not the noisy input.

The published medians show reduced runtime for v2 in 42 of 43 configurations. The chart summarizes the median of the ratios of the v1 and v2 median runtimes within each benchmark family. It is not the median of all individual trial-level speed-ups.

```{figure} images/benchmark-speedup.svg
:alt: Horizontal chart showing median speed-up by benchmark family, with all five families above one.

Derived from the published median times, with a dashed line at parity. Larger ratios mean shorter v2 runtimes.
```

The complete numeric data used for the charts are available as {download}`CSV <data/benchmark_v1_v2.csv>`.

## Third-order tensors

The test suite includes the swimmer (32 × 32 × 256, R=50), handwritten digits (20 × 20 × 5000, R=150), the 7 × 7 matrix multiplication tensor (49 × 49 × 49, R=236) and rank-15 swamp/bottleneck families of shape 300 × 300 × 300. The collinearity parameter is smaller for more nearly collinear factors. Noisy cases add independent Gaussian noise scaled by 0.01. Clean cases have no added noise.

| Tensor | R | Relative error (v1) | Relative error (v2) | Time (v1, s) | Time (v2, s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swimmer | 50 | 9.35e-4 | 5.52e-4 | 1.748 | 0.621 |
| Handwritten digits | 150 | 0.08297 | 0.08224 | 6.189 | 3.292 |
| Matrix multiplication | 236 | 0.4051 | 0.3929 | 13.943 | 11.974 |
| Swamp c=0.1 | 15 | 0.04767 | 0.05568 | 1.631 | 0.848 |
| Swamp c=0.5 | 15 | 0.1052 | 0.1083 | 1.599 | 0.840 |
| Swamp c=0.9 | 15 | 0.2421 | 0.2278 | 1.692 | 0.748 |
| Double bottleneck c=0.1 | 15 | 0.2379 | 0.2379 | 1.430 | 0.572 |
| Double bottleneck c=0.5 | 15 | 0.2883 | 0.2201 | 1.381 | 0.559 |
| Double bottleneck c=0.9 | 15 | 0.2381 | 0.2142 | 1.365 | 0.590 |
| Swamp c=0.1 (clean) | 15 | 0.003136 | 0.001683 | 1.523 | 1.175 |
| Swamp c=0.5 (clean) | 15 | 0.008876 | 0.004396 | 1.757 | 1.055 |
| Swamp c=0.9 (clean) | 15 | 4.02e-7 | 4.56e-15 | 1.562 | 0.951 |
| Double bottleneck c=0.1 (clean) | 15 | 0.2365 | 0.2365 | 1.381 | 0.658 |
| Double bottleneck c=0.5 (clean) | 15 | 0.2189 | 0.2104 | 1.385 | 0.636 |
| Double bottleneck c=0.9 (clean) | 15 | 0.2501 | 0.2135 | 1.373 | 0.638 |

The swimmer improved in both median time and residual. Not all cases improved in accuracy: the noisy swamps at c=0.1 and c=0.5 have higher median errors in v2. The clean swamp at c=0.9 improves from 4.02e-7 to 4.56e-15.

## Higher-order tensors

Both families are constructed from five rank-one terms. One varies the dimension of an order-four tensor from 10 to 80, while the other varies the order from 3 to 8 with all dimensions 10. The two families use distinct 10 × 10 × 10 × 10 tensors. Each tensor is reused for 30 computations per method and version.

### dGN · variable dimension

| Dimension | Relative error (v1) | Relative error (v2) | Time (v1, s) | Time (v2, s) |
| --- | ---: | ---: | ---: | ---: |
| n=10 | 3.36e-15 | 1.72e-15 | 1.856 | 0.174 |
| n=20 | 2.16e-15 | 1.94e-15 | 1.745 | 0.269 |
| n=30 | 1.98e-15 | 1.91e-15 | 1.790 | 0.228 |
| n=40 | 2.27e-15 | 2.25e-15 | 1.783 | 0.284 |
| n=50 | 1.92e-15 | 1.92e-15 | 1.915 | 0.409 |
| n=60 | 2.08e-15 | 2.17e-15 | 2.081 | 0.579 |
| n=70 | 2.21e-15 | 2.52e-15 | 2.456 | 0.909 |
| n=80 | 2.40e-15 | 2.26e-15 | 2.734 | 1.428 |

### dGN · variable order

| Order | Relative error (v1) | Relative error (v2) | Time (v1, s) | Time (v2, s) |
| --- | ---: | ---: | ---: | ---: |
| L=3 | 2.43e-15 | 1.43e-15 | 1.092 | 0.120 |
| L=4 | 8.22e-15 | 1.67e-15 | 1.895 | 0.155 |
| L=5 | 5.08e-7 | 2.39e-15 | 1.082 | 0.248 |
| L=6 | 4.78e-7 | 3.76e-15 | 1.200 | 0.513 |
| L=7 | 9.84e-7 | 4.95e-15 | 2.684 | 2.090 |
| L=8 | 4.53e-2 | 1.34e-14 | 16.748 | 17.152 |

### CPD-TTD · variable dimension

| Dimension | Relative error (v1) | Relative error (v2) | Time (v1, s) | Time (v2, s) |
| --- | ---: | ---: | ---: | ---: |
| n=10 | 1.38e-8 | 2.10e-7 | 2.141 | 0.163 |
| n=20 | 5.11e-9 | 2.22e-8 | 2.145 | 0.121 |
| n=30 | 1.17e-9 | 2.77e-8 | 2.156 | 0.154 |
| n=40 | 7.52e-10 | 2.04e-7 | 2.238 | 0.204 |
| n=50 | 1.67e-10 | 9.03e-8 | 2.276 | 0.305 |
| n=60 | 2.75e-10 | 5.69e-10 | 2.414 | 0.498 |
| n=70 | 7.37e-12 | 3.19e-7 | 2.816 | 0.765 |
| n=80 | 8.46e-12 | 1.79e-8 | 3.251 | 1.234 |

### CPD-TTD · variable order

| Order | Relative error (v1) | Relative error (v2) | Time (v1, s) | Time (v2, s) |
| --- | ---: | ---: | ---: | ---: |
| L=3 | 4.55e-15 | 2.11e-15 | 1.126 | 0.130 |
| L=4 | 2.46e-9 | 6.75e-7 | 2.146 | 0.231 |
| L=5 | 8.15e-10 | 2.00e-7 | 3.182 | 0.179 |
| L=6 | 7.95e-9 | 3.51e-7 | 4.256 | 0.294 |
| L=7 | 2.31e-8 | 4.21e-7 | 6.499 | 1.653 |
| L=8 | 1.35e-8 | 6.63e-7 | 21.735 | 16.995 |

### Accuracy versus speed

```{figure} images/benchmark-accuracy.svg
:alt: Log-scale chart of v2 median relative error versus tensor order for dGN and CPD-TTD.

Variable-order benchmark, v2 medians. CPD-TTD is often faster in these experiments, but its median errors are higher for orders above three. The methods should not be compared by time alone.
```

The original README also reports the following counts across 420 higher-order trials per method and version:

| Method | Trials per version | e > 1e-5 (v1) | e > 1e-5 (v2) | e > 1e-3 (v1) | e > 1e-3 (v2) |
| --- | ---: | ---: | ---: | ---: | ---: |
| dGN | 420 | 39 | 11 | 36 | 10 |
| CPD-TTD | 420 | 9 | 0 | 2 | 0 |

For dGN, the fraction reaching a relative error at most 1e-12 rose from 70.7% to 97.4%. In this experiment, CPD-TTD v2 has no trial with relative error above 1e-5. These results are specific to these tensors and settings.

## Run your own benchmark

For a fair measurement, separate JIT compilation from timed calls and compare the same tensors, methods and error metrics. Record the Tensor Fox version, hardware, thread count, BLAS backend and numerical options. Use multiple initializations and report both the distribution of errors and timings. For very large sparse tensors, measure temporary disk space and peak RAM as well.

```python
import time
import numpy as np
import TensorFox as tfx

np.random.seed(7)
T, _ = tfx.gen_rand_tensor([20, 24, 28], 3)
options = tfx.make_options()
options.num_threads = 1
options.display = 0

# Exercise this exact path before measuring it.
tfx.cpd(T, 3, options)
rows = []
for _ in range(10):
    start = time.perf_counter()
    factors, output = tfx.cpd(T, 3, options)
    rows.append((time.perf_counter() - start, output.rel_error))
rows = np.asarray(rows)
print('Median seconds:', np.median(rows[:, 0]))
print('Median relative error:', np.median(rows[:, 1]))
print('Worst relative error:', np.max(rows[:, 1]))
```

The library also provides `stats` for repeated CPD trials and `warmup` to exercise common code paths across tensor orders. A warm-up for one signature does not necessarily cover other dtypes, layouts or methods.

For the original comparisons with other solvers, see Chapter 4 of the [thesis](references.md). Historical comparisons should not be interpreted as a claim about the relative speed of current releases of those solvers. For correctness tests, the repository includes a [test suite](https://github.com/felipebottega/Tensor-Fox/tree/master/tests) with independent reference computations, including sparse and out-of-core cases.
