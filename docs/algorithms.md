# How Tensor Fox computes a CPD

Tensor Fox provides several numerical strategies for the same low-rank approximation problem. The choice changes runtime, memory use and convergence behavior, but not the meaning of the returned factor matrices.

## The computation pipeline

```{figure} images/pipeline.svg
:alt: Tensor input, MLSVD, initialization, numerical solver, uncompression of factor matrices and validation of error.

The main workflow, adapted from Figure 4.1 of the author's thesis. The sparse and CPD-TTD branches extend the original dGN pipeline.
```

1. Validate the requested rank and dimensions and reorder modes internally when useful.
2. Compute a truncated MLSVD, normally reducing the dimensions of the problem. Sparse input requires this stage.
3. Construct a starting CPD in the compressed space.
4. Compute a CPD using dGN, ALS or the CPD-TTD strategy.
5. Uncompress the factor matrices and restore the original mode order. For dense dGN/ALS, an optional refinement can operate in the original space.
6. Evaluate the approximation error.

If the MLSVD factor matrices are $\widetilde{\mathbf{U}}^{(\ell)}$ and the core CPD factor matrices are $\mathbf{W}^{(\ell)}$, the uncompressed CPD factor matrices are $\widetilde{\mathbf{W}}^{(\ell)}=\widetilde{\mathbf{U}}^{(\ell)}\mathbf{W}^{(\ell)}$, as in Section 4.1.4 of the thesis. This avoids repeatedly solving the optimization problem in all original dimensions.

## Damped Gauss-Newton (dGN)

The default method is `dGN`. Let $\mathbf{w}=[\operatorname{vec}(\mathbf{W}^{(1)})^T,\ldots,\operatorname{vec}(\mathbf{W}^{(L)})^T]^T$ contain all factor entries and $\mathbf{f}(\mathbf{w})=\operatorname{vec}(\mathcal{T}-\widetilde{\mathcal{T}}(\mathbf{w}))$, as in Section 3.4 of the thesis. The objective is

$$
F(\mathbf{w})=\frac{1}{2}\|\mathbf{f}(\mathbf{w})\|^2,\qquad \nabla F(\mathbf{w})=\mathbf{J}_f(\mathbf{w})^T\mathbf{f}(\mathbf{w}).
$$

Gauss-Newton approximates the Hessian by $\mathbf{J}_f^T\mathbf{J}_f$. Tensor Fox uses damping to address rank deficiencies and numerical instability. A typical step solves a system of the form

$$
(\mathbf{J}_f^T\mathbf{J}_f+\mu\mathbf{D})\mathbf{x}=-\mathbf{J}_f^T\mathbf{f},\qquad \mathbf{w}^{(k+1)}=\mathbf{w}^{(k)}+\mathbf{x},
$$

where $\mathbf{D}$ is a diagonal regularization matrix and $\mu$ controls damping. The implementation exploits Gram matrices and tensor-product structure instead of materializing the full Jacobian in its matrix-free conjugate-gradient path. Step acceptance and fallback strategies help handle difficult regions of the objective.

The number of factor parameters is $R\sum_{\ell=1}^L\widetilde R_\ell$ in the compressed space. Denote this number by $p$. A dense $p\times p$ approximate Hessian can become expensive, making the default iterative inner solver attractive for larger problems. Conjugate gradient is still an approximation: the quality of the step depends on conditioning, regularization and the inner iteration budget.

## Alternating least squares (ALS)

ALS fixes all but one factor matrix and solves a linear least-squares subproblem for that factor, cycling over modes. This can be cheap per iteration, but highly collinear factors can produce slow convergence (often called a swamp). It is a useful baseline, not a uniformly inferior or superior algorithm.

## CPD tensor train (CPD-TTD)

For higher-order tensors with sufficiently small tensor rank, the TTD can replace one large high-order optimization by a sequence of coupled third-order problems. In Tensor Fox, the TT-SVD produces cores and the internal CPDs progressively determine the factors of the original tensor. Later core problems can keep one factor fixed. Multiple trials and epochs can help when one core fit is poor.

The approach is intended for tensors whose factor matrices have full column rank. Prefer dGN when $R>\min_\ell I_\ell$. The code can attempt to inflate dimensions, but this does not remove the numerical limitations of the method. Compare accuracy as well as runtime.

## Choosing a method

| Method | When to try it | Main trade-off |
| --- | --- | --- |
| `dGN` | General-purpose CPD, especially when accuracy matters | More complex steps and iterative linear solves |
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

For the underlying derivations, see thesis chapters 2-4, especially sections 3.5, 4.1 and 4.6 in [References](references.md).
