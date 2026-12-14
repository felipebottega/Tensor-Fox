# Mathematical background

This chapter introduces the mathematical objects used throughout Tensor Fox. The notation follows the author's thesis, with mode numbers starting at 1 in equations. NumPy array indices start at 0.

## Tensors, order and shape

A tensor of order $L$ can be represented in coordinates as a multidimensional array $T\in\mathbb R^{I_1\times\cdots\times I_L}$. A vector has order one, a matrix order two, and a stack of matrices order three. Order is the number of axes, not the rank.

![Vectors, matrices and higher-order tensors, from the Tensor Fox repository.](images/tensor-intuition.png)

For a third-order tensor, fixing two indices gives a *fiber* (a vector); fixing one gives a *slice* (a matrix). The number of dense entries grows as $\prod_{\ell=1}^L I_\ell$.

## Outer products and canonical polyadic decomposition

Given nonzero vectors $w^{(\ell)}\in\mathbb R^{I_\ell}$, their outer product is a rank-one tensor with entries

$$
(w^{(1)}\otimes\cdots\otimes w^{(L)})_{i_1\ldots i_L}
=\prod_{\ell=1}^L w^{(\ell)}_{i_\ell}.
$$

The CPD represents a tensor as a sum of these separable terms:

$$
\widehat T=\sum_{r=1}^R w_r^{(1)}\otimes\cdots\otimes w_r^{(L)},\qquad
W^{(\ell)}=[w_1^{(\ell)},\ldots,w_R^{(\ell)}].
$$

Tensor Fox stores a CPD as a list of matrices $W^{(\ell)}\in\mathbb R^{I_\ell\times R}$, with weights absorbed into the columns. Storing the factors takes $R\sum_{\ell}I_\ell$ scalar values rather than $\prod_{\ell}I_\ell$. This describes representation size, not peak solver memory.

```{figure} images/cpd.svg
:alt: A third-order tensor represented by rank-one outer products of vectors.

One column from each factor matrix defines a rank-one term.
```

For a 100 × 100 × 100 tensor, a rank-10 model stores 3,000 factor values instead of 1,000,000 dense values (about 333 times fewer scalar entries). Whether such a low-rank approximation is accurate depends on the data.

### Rank, ambiguity and conditioning

CP rank is the minimum number of rank-one terms needed for an exact representation. Finding it is generally NP-hard. Unlike matrix SVD, a CPD need not be orthogonal; uniqueness is conditional, and column permutation and compensating rescaling are unavoidable ambiguities.

For order three and higher, sets of tensors of bounded CP rank need not be closed. A sequence of rank-$R$ tensors may converge to one of higher rank (border rank). In such a case the best rank-$R$ approximation may not exist, although the infimum of the error does. Large, mutually cancelling factors can be a symptom of degeneracy.

## Unfolding and multilinear rank

Unfolding mode $\ell$ arranges the tensor's mode-$\ell$ fibers as the columns of a matrix:

$$
T_{(\ell)}\in\mathbb R^{I_\ell\times\prod_{j\ne\ell}I_j}.
$$

The multilinear rank is the tuple of matrix ranks of all mode unfoldings. Every tensor of CP rank at most $R$ has unfolding ranks at most $R$; the converse does not generally hold.

In Tensor Fox, `unfold(T, mode)` uses mode numbers **1 through L** and its own Fortran-order convention. `foldback` is the corresponding inverse. `unfold_C` provides a different ordering; do not interchange conventions without checking the column permutation.

## MLSVD and Tucker representation

The multilinear singular value decomposition (MLSVD, or HOSVD) is a higher-order analogue of SVD:

$$
T=S\times_1 U^{(1)}\times_2\cdots\times_L U^{(L)}.
$$

The columns of the $U^{(\ell)}$ are orthonormal and the full MLSVD core is all-orthogonal. Keeping only selected columns yields a smaller core $S$ of shape $(k_1,\ldots,k_L)$. The approximation is the projection onto the product of the selected subspaces. This is a Tucker-type representation, not a CPD.

```{figure} images/mlsvd.svg
:alt: Large tensor, three orthonormal basis matrices and a smaller core linked by projection and reconstruction.

MLSVD compression changes the dimensions of the optimization problem while retaining a subspace in each mode.
```

CP rank and multilinear rank measure different structures. Tucker/MLSVD is useful for dimensionality reduction; CPD is particularly useful when individual separable components are of interest.

## Tensor Train

A Tensor Train (TT) represents each entry through a product of small matrices:

$$
T_{i_1\ldots i_L}=G_1(i_1)G_2(i_2)\cdots G_L(i_L),
$$

where the first and last boundary ranks are one. The TT ranks specify the dimensions of the contracted indices. The Tensor Fox TT-CPD algorithm uses a particular rank-$R$ train representation and solves a sequence of third-order CPD problems; the final result is still a list of CP factors, not TT cores.

![Tensor Train representation from the project tutorial.](images/tensor-train.png)

For more detail, see thesis chapters 1–4 in [References](references.md), and the [algorithm guide](algorithms.md).
