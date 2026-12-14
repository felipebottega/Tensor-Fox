# How Tensor Fox computes a CPD

Tensor Fox provides several numerical strategies for the same low-rank approximation problem. The choice changes runtime, memory use and convergence behavior, but not the meaning of the returned factor matrices.

## The computation pipeline

```{figure} images/pipeline.svg
:alt: Tensor input, MLSVD, initialization, numerical solver, lifting of factors and validation of error.

The main workflow, adapted from Figure 4.1 of the author's thesis. The sparse and Tensor Train branches extend the original algorithm.
```

1. Validate the requested rank and dimensions; reorder modes internally when useful.
2. Compute a truncated MLSVD, normally reducing the dimensions of the problem. Sparse input requires this stage.
3. Construct a starting CPD in the compressed space.
4. Fit factors using dGN, ALS or the Tensor Train strategy.
5. Lift compressed factors back into the original space and restore the original mode order. For dense dGN/ALS, an optional refinement can operate in the original space.
6. Evaluate the approximation error.

If the orthonormal compression matrices are $U^{(\ell)}$ and the core has factors $B^{(\ell)}$, the full-space factors are simply $W^{(\ell)}=U^{(\ell)}B^{(\ell)}$. This avoids repeatedly solving the optimization problem in all original dimensions.

## Damped Gauss–Newton (dGN)

The default method is `dGN`. Let $x$ contain all factor entries and $f(x)=\operatorname{vec}(\widehat T(x)-T)$. The objective is

$$
F(x)=\tfrac12\|f(x)\|_2^2,\qquad \nabla F(x)=J(x)^\top f(x).
$$

Gauss–Newton approximates the Hessian by $J^\top J$. Tensor Fox uses damping to address rank deficiencies and numerical instability. A typical step solves a system of the form

$$
(J^\top J+\mu D)\,\Delta x=-J^\top f,
$$

where $D$ is a regularization matrix and $\mu$ controls damping. The implementation exploits Gram matrices and tensor-product structure instead of materializing the full Jacobian in its matrix-free conjugate-gradient path. Step acceptance and fallback strategies help handle difficult regions of the objective.

The number of factor parameters is $p=R\sum_\ell k_\ell$ in the compressed space. A dense $p\times p$ approximate Hessian can become expensive, making the default iterative inner solver attractive for larger problems. Conjugate gradient is still an approximation: the quality of the step depends on conditioning, regularization and the inner iteration budget.

## Alternating least squares (ALS)

ALS fixes all but one factor matrix and solves a linear least-squares subproblem for that factor, cycling over modes. This can be cheap per iteration, but highly collinear factors can produce slow convergence (often called a swamp). It is a useful baseline, not a uniformly inferior or superior algorithm.

## Tensor Train CPD (TT-CPD)

For higher-order tensors with sufficiently small CP rank, a Tensor Train can replace one large high-order optimization by a sequence of coupled third-order problems. In Tensor Fox, the TT-SVD produces cores and the internal CPDs progressively determine the factors of the original tensor. Later core problems can keep one factor fixed. Multiple trials and epochs can help when one core fit is poor.

The approach is intended for tensors whose factor matrices have full column rank. Prefer dGN when $R>\min_\ell I_\ell$; the code can attempt to inflate dimensions, but this does not remove the numerical limitations of the method. Compare accuracy as well as runtime.

## Choosing a method

| Method | When to try it | Main trade-off |
| --- | --- | --- |
| `dGN` | General-purpose CPD, especially when accuracy matters | More complex steps; iterative linear solves |
| `als` | Simple baseline or inexpensive iterations | Can stagnate with correlated factors |
| `ttcpd` | Higher-order, low-rank models | Error can propagate between core decompositions |

```python
options = tfx.make_options()
options.method = 'dGN'       # or 'als', 'ttcpd'
options.inner_method = 'cg'  # relevant to dGN
factors, output = tfx.cpd(T, R, options)
```

This fragment assumes you already have `T`, `R` and `import TensorFox as tfx`. See [Quickstart](quickstart.md) for a complete example.

## Initialization and nonconvexity

`random` initializes factor matrices from Gaussian draws. `smart` and `smart_random` exploit the MLSVD core. You can also supply a list of starting factor matrices in the original mode order. None of these strategies guarantees the global optimum of the CPD objective. A sensible experimental workflow compares multiple starts at a fixed rank before changing the rank or declaring a model inadequate.

For the underlying derivations, see thesis chapters 2–4, especially sections 3.5, 4.1 and 4.6 in [References](references.md).
