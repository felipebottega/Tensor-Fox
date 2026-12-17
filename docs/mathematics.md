# Mathematical background

This chapter introduces the mathematical objects used throughout Tensor Fox. We follow the notation in Section 1.1 of the thesis. Scalars are written in lower case, vectors in bold lower case, matrices in bold upper case and tensors in calligraphic upper case. Superscripts in parentheses identify members of a sequence. Mode numbers start at 1 in equations. NumPy array indices start at 0. In Python examples, `T`, `S`, `U` and `W` denote the corresponding arrays.

## Tensors, order and shape

A tensor of order $L$ can be represented in coordinates as a multidimensional array $\mathcal{T}\in\mathbb R^{I_1\times\cdots\times I_L}$. A vector has order one, a matrix order two, and a stack of matrices order three. Order is the number of axes, not the rank.

![Vectors, matrices and higher-order tensors, from the Tensor Fox repository.](images/tensor-intuition.png)

For a third-order tensor, fixing two indices gives a *fiber* (a vector). Fixing one gives a *slice* (a matrix). The number of dense entries grows as $\prod_{\ell=1}^L I_\ell$.

## Tensor products and canonical polyadic decomposition

We write $\|\mathcal{T}\|$ for the Frobenius norm, following the thesis. Given nonzero vectors $\mathbf{w}^{(\ell)}\in\mathbb R^{I_\ell}$, their tensor product is a rank-one tensor with entries

$$
(\mathbf{w}^{(1)}\otimes\cdots\otimes \mathbf{w}^{(L)})_{i_1\ldots i_L}
=\prod_{\ell=1}^L \mathbf{w}^{(\ell)}_{i_\ell}.
$$

A rank-$R$ CPD approximates a tensor by a sum of $R$ rank-one tensors:

$$
\widetilde{\mathcal{T}}=\sum_{r=1}^R \mathbf{w}_r^{(1)}\otimes\cdots\otimes \mathbf{w}_r^{(L)},\qquad
\mathbf{W}^{(\ell)}=[\mathbf{w}_1^{(\ell)},\ldots,\mathbf{w}_R^{(\ell)}].
$$

The matrices $\mathbf{W}^{(\ell)}\in\mathbb R^{I_\ell\times R}$ are the **factor matrices of the CPD**, and their columns $\mathbf{w}^{(\ell)}_r$ are its **factors**. Tensor Fox stores a CPD as a list of these factor matrices, with weights absorbed into their columns. Storing the factors takes $R\sum_{\ell}I_\ell$ scalar values rather than $\prod_{\ell}I_\ell$. This describes representation size, not peak solver memory.

```{figure} images/cpd.svg
:alt: A third-order tensor represented by rank-one outer products of vectors.

One column from each factor matrix defines a rank-one term.
```

For a 100 × 100 × 100 tensor, a rank-10 model stores 3,000 factor values instead of 1,000,000 dense values (about 333 times fewer scalar entries). Whether such a low-rank approximation is accurate depends on the data.

### Rank, ambiguity and conditioning

The rank of a tensor, denoted by $\operatorname{rank}(\mathcal{T})$, is the minimum number of rank-one terms needed for an exact representation. Finding it is generally NP-hard. Unlike matrix SVD, a CPD need not be orthogonal. Uniqueness is conditional, and column permutation and compensating rescaling are unavoidable ambiguities.

For order three and higher, sets of tensors of bounded rank need not be closed. A sequence of rank-$R$ tensors may converge to one of higher rank (border rank). In such a case the best rank-$R$ approximation may not exist, although the infimum of the error does. Large, mutually cancelling factors can be a symptom of degeneracy.

## Unfolding and multilinear rank

The **mode-$\ell$ unfolding** of $\mathcal{T}$ is the matrix $\mathbf{T}_{(\ell)}$ formed by arranging its mode-$\ell$ fibers as columns (Section 2.1.1 of the thesis):

$$
\mathbf{T}_{(\ell)}\in\mathbb R^{I_\ell\times\prod_{j\ne\ell}I_j}.
$$

The mode-$\ell$ rank is $\operatorname{rank}^{(\ell)}(\mathcal{T})=\operatorname{rank}(\mathbf{T}_{(\ell)})$. The multilinear rank is the tuple of these ranks. An unfolding is a matrix representation of a tensor, **not** a factor matrix. Every tensor of rank at most $R$ has unfolding ranks at most $R$. The converse does not generally hold.

In Tensor Fox, `unfold(T, mode)` uses mode numbers **1 through L** and its own Fortran-order convention. `foldback` is the corresponding inverse. `unfold_C` provides a different ordering. Do not interchange conventions without checking the column permutation.

## MLSVD and Tucker representation

The multilinear singular value decomposition (MLSVD) is a higher-order analogue of the singular value decomposition (SVD). We use the thesis notation for multilinear multiplication, $(\mathbf{M}^{(1)},\ldots,\mathbf{M}^{(L)})\cdot\mathcal{T}$:

$$
\mathcal{T}=(\mathbf{U}^{(1)},\ldots,\mathbf{U}^{(L)})\cdot\mathcal{S}.
$$

The matrices $\mathbf{U}^{(\ell)}$ are the **MLSVD factor matrices**, obtained from the left singular vectors of the mode-$\ell$ unfoldings $\mathbf{T}_{(\ell)}$. Their columns are orthonormal, and the full MLSVD core is all-orthogonal. Keeping only selected columns yields a truncated core $\widetilde{\mathcal{S}}$ of shape $(\widetilde R_1,\ldots,\widetilde R_L)$. In the notation of Section 4.1.1, the approximation is $\widetilde{\mathcal{T}}=(\widetilde{\mathbf{U}}^{(1)},\ldots,\widetilde{\mathbf{U}}^{(L)})\cdot\widetilde{\mathcal{S}}$. This is a Tucker-type representation, not a CPD.

```{figure} images/mlsvd.svg
:alt: Large tensor, a smaller core and MLSVD factor matrices linked by compression and uncompression.

MLSVD compression changes the dimensions of the optimization problem while retaining a subspace in each mode.
```

Thus $\mathbf{U}^{(\ell)}$ denotes an MLSVD factor matrix, whereas $\mathbf{W}^{(\ell)}$ denotes a CPD factor matrix. When a CPD is computed on the core, the uncompressed CPD factor matrix is $\widetilde{\mathbf{W}}^{(\ell)}=\widetilde{\mathbf{U}}^{(\ell)}\mathbf{W}^{(\ell)}$, as in Section 4.1 of the thesis.

Rank and multilinear rank measure different structures. The MLSVD is useful for dimensionality reduction. CPD is particularly useful when individual separable components are of interest.

## Tensor train decomposition

The tensor train decomposition (TTD) approximates a tensor through a product of small matrices, as in Equation 4.2 of the thesis:

$$
\widetilde{t}_{i_1\ldots i_L}=\mathbf{G}^{(1)}(i_1)\mathbf{G}^{(2)}(i_2)\cdots\mathbf{G}^{(L)}(i_L),
$$

Here $\mathbf{G}^{(\ell)}(i_\ell)$ has shape $r_{\ell-1}\times r_\ell$, with $r_0=r_L=1$. The TT-ranks specify the dimensions of the contracted indices, and $\mathcal{G}^{(\ell)}$ denotes a core of the TTD. The Tensor Fox CPD-TTD algorithm uses a particular TTD with internal ranks $R$ and solves a sequence of third-order CPD problems. The final result is still a list of factor matrices of the CPD, not cores of the TTD.

![Tensor train decomposition representation from the project tutorial.](images/tensor-train.png)

For more detail, see thesis chapters 1-4 in [References](references.md), and the [algorithm guide](algorithms.md).
