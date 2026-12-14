# Tensor Fox

[![Documentation](https://readthedocs.org/projects/tensor-fox/badge/?version=latest)](https://tensor-fox.readthedocs.io/en/latest/)
[![PyPI](https://img.shields.io/pypi/v/TensorFox)](https://pypi.org/project/TensorFox/)
[![Downloads](https://img.shields.io/pypi/dm/TensorFox)](https://pypistats.org/packages/tensorfox)
[![License](https://img.shields.io/github/license/felipebottega/Tensor-Fox)](https://github.com/felipebottega/Tensor-Fox/blob/master/LICENSE)
[![Stars](https://img.shields.io/github/stars/felipebottega/Tensor-Fox)](https://github.com/felipebottega/Tensor-Fox/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/felipebottega/Tensor-Fox)](https://github.com/felipebottega/Tensor-Fox/commits/master/)

Tensor Fox is a high performance package of multilinear algebra and tensor routines, with focus on the Canonical Polyadic Decomposition (CPD), also called PARAFAC or CANDECOMP. We recommend [the wikipedia article](https://en.wikipedia.org/wiki/Tensor_rank_decomposition) for a introduction to this decomposition. In this package you will find an efficient CPD solver, a great variety of parameters for fine tuning, support to sparse tensors, routines to test models and tensor behavior, rank estimate, statistics, and many more!

## Table of Contents
- [:fox_face: Motivation](#motivation)
- [:fox_face: Getting Started](#started)
- [:fox_face: Performance](#performance)
- [:fox_face: Structure of Tensor Fox](#structure-of-tensor-fox)
- [:fox_face: About Sparse Dot MKL](#sparse-dot-mkl)
- [:fox_face: Author](#author)
- [:fox_face: License](#license)
- [:fox_face: References](#references)

## :fox_face: Motivation

 Multidimensional data structures are common these days, and extracting useful information from them is crucial for several applications. For bidimensional data structures (i.e., matrices), one can rely on decompositions such as the [Singular Value Decomposition](https://en.wikipedia.org/wiki/Singular_value_decomposition) (SVD) for instance. There are two  possible generalizations of the SVD for multidimensional arrays of higher order: the *multilinear singular value decomposition* (MLSVD) and the *canonical polyadic decomposition* (CPD). The former can be seen as a [PCA](https://en.wikipedia.org/wiki/Principal_component_analysis) of higher order and is useful for dimensionality reduction, whereas the latter is useful to detect latent variables. Computing the MLSVD is just a matter of computing several SVD's, but the CPD is a challenging problem.

![tensor-intuition](https://github.com/felipebottega/Tensor-Fox/blob/master/readme_files/tensor-intuition.png?raw=True)

 Determinating the [rank](https://en.wikipedia.org/wiki/Tensor_rank_decomposition#Tensor_rank) of a tensor is a NP-hard problem, so the best option is to rely on heuristics, guessing and estimate. Although the value of the rank is a hard task, once we have its value or a reasonable estimate, computing an approximated CPD is a polynomial task. There are several implementations of algorithms to compute a CPD, but most of them relies on the *alternating least squares* (ALS) algorithm, which is cheap to compute but has severe convergence issues. Algorithms like the *damped Gauss-Newton* (dGN) are more robust but in general are much more costly. Tensor Fox is a CPD solver for Python (with Numpy and Numba as backend) which manages to use the dGN algorithm plus the Tensor Train Decomposition in a cheap way, being robust while also being competitive with ALS in terms of speed. Furthermore, Tensor Fox offers several additional multilinear algebra routines. 

## :fox_face: Getting started

### Installing with [pip](https://pypi.org/project/TensorFox/)

The only pre-requisite is to have **Python 3** installed. After this you just need to run the following command within your env:

```
pip install TensorFox
```

### MKL environment and Miniforge

For optimal performance, we recommend using Tensor Fox with Intel MKL as the BLAS/LAPACK backend. Tensor Fox relies heavily on dense linear algebra operations, including matrix multiplications, QR factorizations, and singular value decompositions, even when processing sparse tensors. Our benchmarks indicate that MKL provides better performance than OpenBLAS, particularly on Intel processors. However, MKL is not required.

To set up a Python environment with MKL using Miniforge on Linux (x86-64), follow these steps:

```
sudo apt update
sudo apt install -y wget
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh
conda create -n tfx_env -c conda-forge python=3.12 numpy scipy numba scikit-learn psutil threadpoolctl pandas matplotlib notebook ipython ipykernel pip "libblas=*=*_mkl" "liblapack=*=*_mkl"
conda activate tfx_env
```

Then install Tensor Fox:

```
pip install TensorFox
```

To verify that MKL is configured correctly, run:

```
conda list | grep -E "^(numpy|scipy|libblas|liblapack|mkl) "
```

The build names of `libblas` and `liblapack` should end with `_mkl`.

**Note:** tfx_env is the name of your Python environment. Feel free to choose a different name.
	
### Creating a tensor 

Let's start importing Tensor Fox and other necessary modules.

![ipynb1](https://github.com/felipebottega/Tensor-Fox/blob/master/readme_files/ipynb1.png?raw=True)

We will create a little tensor **T** just to see how Tensor Fox works at its basics. Consider the tensor defined below (the frontal slices of **T** are shown).

![alt_text](https://github.com/felipebottega/Tensor-Fox/blob/master/readme_files/formula1.png?raw=True)

![alt_text](https://github.com/felipebottega/Tensor-Fox/blob/master/readme_files/ipynb2.png?raw=True)

### Computing the CPD

Now let's turn to the most important tool of Tensor Fox, the computation of the CPD. We can compute the corresponding CPD simply calling the function **cpd** with the tensor and the rank as arguments. This is just the tip of the iceberg of Tensor Fox, to know more check out the [tutorial](https://github.com/felipebottega/Tensor-Fox/tree/master/tutorial) and the [examples of applications](https://github.com/felipebottega/Tensor-Fox/tree/master/examples). 

![alt_text](https://github.com/felipebottega/Tensor-Fox/blob/master/readme_files/ipynb3.png?raw=True)

## :fox_face: Performance

The following benchmarks compare Tensor Fox 2.0.0 with the implementation associated with the author's PhD thesis [11], referred to here as Tensor Fox 1.0.0 (v1). The experiments were performed on an Intel Core i7-9700 processor with 8 cores and 64 GB of RAM. For each tensor and method, 30 CPDs were computed with each version, using the default parameters except for the choice of method. The tables show the medians of the relative errors and running times.

### Third order tensors

1) *Swimmer*: A set of 256 images of dimensions 32 x 32 representing a swimmer. Each image contains an invariant torso of 12 pixels and four limbs of 6 pixels that can be in one of four positions. The tensor has dimensions 32 x 32 x 256 and is approximated with rank R = 50. Its construction is illustrated in [this tutorial](https://github.com/felipebottega/Tensor-Fox/blob/master/tutorial/7-first_problem.ipynb).

2) *Handwritten digits*: A tensor of dimensions 20 x 20 x 5000 containing images of handwritten digits from 0 to 9, with 500 images per digit. We compute a CPD with R = 150. See also [this example](https://github.com/felipebottega/Tensor-Fox/blob/master/examples/digit_recognizer_cpd.ipynb) of tensor learning for classification.

3) *Matrix multiplication*: Multiplication of two square n x n matrices can be represented by a tensor of dimensions n² x n² x n². We use n = 7, giving a tensor of dimensions 49 x 49 x 49, and compute a CPD with R = 236.

4) *Swamps*: Rank-15 tensors of dimensions 300 x 300 x 300 with collinear factor vectors. The parameter c = 0.1, 0.5 or 0.9 controls collinearity, with smaller values corresponding to more nearly collinear vectors. These tensors are used to study difficult convergence behavior.

5) *Double bottlenecks*: Rank-15 tensors of dimensions 300 x 300 x 300, in which only the first two columns of each factor matrix are modified to introduce collinearity. We use the same values of c as in the swamp experiments.

For the swamps and double bottlenecks, we consider both noisy and clean tensors. In the noisy cases, 0.01 times a tensor with independent standard normal entries is added to the original tensor. The approximation error is measured against the original noiseless tensor in both cases. The relative error is the Frobenius norm of the residual divided by the Frobenius norm of the original tensor.

#### Results (30 trials per tensor and version)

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

Tensor Fox 2 is faster in all 15 cases, with speed-ups from 1.16x to 2.82x and a median speed-up of 2.10x across cases. The swimmer tensor shows an improvement in both time and error. In the clean swamp with c = 0.9, the median error decreases from 4.02e-7 to 4.56e-15. On the other hand, the median errors increase for the noisy swamps with c = 0.1 and c = 0.5.

### Higher order tensors

We generate two families of rank-5 tensors whose factor matrices have entries drawn from the standard normal distribution:

- *Variable dimension*: Fourth order tensors of dimensions n x n x n x n, with n = 10, 20, ..., 80.
- *Variable order*: Tensors of order L = 3, 4, ..., 8, with every mode of dimension 10.

The two families contain distinct fourth order tensors of dimension 10. Each of the 14 tensors is reused for 30 computations per method and version. We compare the direct damped Gauss-Newton approach (dGN, `method='dGN'`) and the tensor train approach (TT-CPD, `method='ttcpd'`).

#### dGN

**Variable dimension (L = 4, R = 5)**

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

**Variable order (all dimensions equal to 10, R = 5)**

| Order | Relative error (v1) | Relative error (v2) | Time (v1, s) | Time (v2, s) |
| --- | ---: | ---: | ---: | ---: |
| L=3 | 2.43e-15 | 1.43e-15 | 1.092 | 0.120 |
| L=4 | 8.22e-15 | 1.67e-15 | 1.895 | 0.155 |
| L=5 | 5.08e-7 | 2.39e-15 | 1.082 | 0.248 |
| L=6 | 4.78e-7 | 3.76e-15 | 1.200 | 0.513 |
| L=7 | 9.84e-7 | 4.95e-15 | 2.684 | 2.090 |
| L=8 | 4.53e-2 | 1.34e-14 | 16.748 | 17.152 |

The median time decreases in 13 of the 14 cases. For the fourth order tensors, the median errors remain of order 1e-15 in both versions, while the speed-ups range from 1.91x to 10.65x. For L = 8, the median error decreases from 4.53e-2 to 1.34e-14 with a small increase in running time.

#### TT-CPD

**Variable dimension (L = 4, R = 5)**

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

**Variable order (all dimensions equal to 10, R = 5)**

| Order | Relative error (v1) | Relative error (v2) | Time (v1, s) | Time (v2, s) |
| --- | ---: | ---: | ---: | ---: |
| L=3 | 4.55e-15 | 2.11e-15 | 1.126 | 0.130 |
| L=4 | 2.46e-9 | 6.75e-7 | 2.146 | 0.231 |
| L=5 | 8.15e-10 | 2.00e-7 | 3.182 | 0.179 |
| L=6 | 7.95e-9 | 3.51e-7 | 4.256 | 0.294 |
| L=7 | 2.31e-8 | 4.21e-7 | 6.499 | 1.653 |
| L=8 | 1.35e-8 | 6.63e-7 | 21.735 | 16.995 |

The speed-ups range from 1.28x to 17.75x. Although the median error increases in 13 cases, it remains below 1e-6 in all cases. These running times are not comparisons at equal achieved accuracy.

#### Speed-up across benchmark families

The bars below represent the median of the individual speed-ups within each family (median time of v1 divided by median time of v2 for each tensor).

```text
Third order                 ██████                                2.10x
dGN, variable dimension     ████████████████                      5.48x
dGN, variable order         ██████████                            3.35x
TT-CPD, variable dimension  ████████████████████████████          9.22x
TT-CPD, variable order      ███████████████████████████           8.98x
```

Overall, the median running time decreases in 42 of the 43 configurations.

#### Accuracy and convergence

The following table counts the number of higher order benchmark trials whose relative errors exceed the indicated thresholds. There are 420 trials per method and version.

| Method | Trials per version | e > 1e-5 (v1) | e > 1e-5 (v2) | e > 1e-3 (v1) | e > 1e-3 (v2) |
| --- | ---: | ---: | ---: | ---: | ---: |
| dGN | 420 | 39 | 11 | 36 | 10 |
| TT-CPD | 420 | 9 | 0 | 2 | 0 |

For dGN, the percentage of trials reaching a relative error of 1e-12 or less increases from 70.7% to 97.4%. For TT-CPD, it remains close to 7% in both versions. Nevertheless, none of the 420 TT-CPD trials with Tensor Fox 2 has a relative error above 1e-5. The results illustrate the trade-off between running time and accuracy of the two approaches.

For the third order tensors, 59.6% of the trials with Tensor Fox 2 reach the median relative error of Tensor Fox 1 within its median running time, using the corresponding reference values for each tensor. For Tensor Fox 1 itself, this percentage is 20.0%.

### Numba and warm-up

Tensor Fox relies on [Numba](https://numba.pydata.org/) for just-in-time (JIT) compilation. The first call to a compiled routine with a new signature can take considerably longer due to compilation. Changing the tensor order, data type, array layout, initialization method or inner algorithm may trigger additional compilations. Performance measurements should therefore be made after the relevant compilations have taken place.

Tensor Fox 2.0.0 introduces the function `warmup`, which compiles the CPD routines using small tensors before the actual computations. It accepts an integer or a nonempty list of integers from 3 to 12, corresponding to the tensor orders to be used. It exercises dense, sparse and out-of-core computations, as well as different solver and initialization options.

```python
import TensorFox as tfx

tfx.warmup(3)          # Prepare the routines for third order tensors.
# tfx.warmup([3, 4, 6])  # Prepare the routines for several tensor orders.
```

The warm-up itself can take time and should be performed before timing the CPD computations. It covers many common execution paths, but a later call with a different signature may still require compilation.

## :fox_face: Structure of Tensor Fox

Tensor Fox is not only a CPD solver, but also a library for tensor computations and multilinear algebra. Many of the routines developed for the CPD can be used independently in other tensor problems. These include tensor decompositions, multilinear products, operations on dense and sparse tensors, out-of-core computations, and tools for numerical analysis and tensor learning. Below we present the modules of Tensor Fox and a selection of their main functions, including some auxiliary routines that may be useful for research.

|**TensorFox**|  |
|---|---|
| cpd | computes an approximate CPD of a dense or sparse tensor **T** with prescribed rank *R*, using dGN, ALS or TT-CPD. Sparse tensors can also be supplied as memory-mapped arrays or files on disk. |
| find_rank | estimates the CP rank of a tensor by computing CPDs with increasing ranks and examining the relative errors. |
| find_mlsvd | selects the number of singular components for the MLSVD by testing successive values and returns the associated decomposition. |
| stats | computes statistics for several CPDs of **T** with rank *R* and random starting points. |
| foxit | computes a CPD and prints and plots relevant information about the computation. |
| cpdtt | computes the tensor train cores of **T** with prescribed internal rank *R*, in the format used by TT-CPD. |
| warmup | compiles the CPD routines for one or several tensor orders (from 3 to 12) using small tensors. |

|**Auxiliar**|  |
|---|---|
| tens2matlab | saves a tensor in a MATLAB file. |
| gen_rand_tensor | generates a random tensor from factor matrices with standard Gaussian entries, with optional additive noise. |
| gen_rand_sparse_tensor | generates a sparse random tensor from sparse factor matrices with standard Gaussian nonzero entries. |
| sparse2txt | saves a sparse tensor in coordinate-value text format. |
| make_options | constructs the complete set of CPD options from the parameters provided by the user. |
| sort_dims | reorders tensor modes by decreasing dimension and returns the corresponding ordering. |
| unsort_dims | restores CPD factors to the original mode ordering. |
| sparse_tensor_info | displays information about the sparse tensor and its storage. |
| memory_usage | returns the current resident memory usage of the process in GiB. |
| tt_error | computes the error between a tensor and its tensor train approximation. |
| sparse_norm_out_of_core | computes the Frobenius norm of a disk-backed sparse tensor in blocks. |
| sparse_residual_out_of_core | computes the relative CPD error restricted to the supplied sparse coordinates, in blocks. |

|**Compression**|  |
|---|---|
| mlsvd | computes a truncated MLSVD of a tensor, with dense and sparse compression approaches. |
| mlsvd_out_of_core | computes a truncated MLSVD of a sparse tensor without explicit unfoldings, including tensors stored on disk. |
| test_truncation | tests prescribed MLSVD truncations and returns their approximation errors. |
| randomized_svd | computes a truncated singular value decomposition using a randomized algorithm. |
| qr_basis | computes the orthonormal factor of an economic QR factorization without explicitly constructing the triangular factor. |
| randomized_gram_eigh | approximates the leading eigenpairs of the implicit active Gram matrix of a sparse unfolding. |
| memory_rank_heuristic | estimates the size of the MLSVD core and determines fallback compression dimensions according to available RAM. |

|**Conversion**|  |
|---|---|
| cpd2tens | converts the factor matrices of a CPD to the corresponding dense tensor. |
| cpd2sparsetens | evaluates a CPD at a prescribed set of tensor coordinates. |
| cpd2unfold1 | computes the first unfolding of the tensor represented by a CPD. |
| x2cpd | converts the vectorized representation of a CPD into its factor matrices. |
| sparse2dense | converts a sparse tensor to its dense representation. |
| dense2sparse | converts a dense tensor to its sparse representation. |
| unfold | computes a mode unfolding of a dense tensor. |
| unfold_C | computes a mode unfolding using the C-order convention. |
| sparse_unfold | computes a sparse mode unfolding of a tensor. |
| foldback | reconstructs a tensor from an unfolding, its mode and the original dimensions. |
| normalize | normalizes the columns of the factor matrices and collects their scaling factors in a diagonal tensor. |
| denormalize | absorbs the scaling factors into the normalized factor matrices. |
| equalize | equalizes the norms of the factor vectors within each rank-one term. |
| change_sign | changes the signs of factor vectors to favor positive means without changing the represented tensor. |
| cpd_error | computes the Frobenius norm of the CPD residual from the first unfolding in blocks, without forming the complete approximation. |
| dense_cpd_error | computes the Frobenius norm of a dense tensor residual without copying contiguous input tensors. |
| load_sparse_files | opens separate sparse values and coordinate files, using memory maps for disk-backed data. |
| load_sparse_coordinate_data | converts coordinate-value arrays or files to the standard sparse format, with support for zero-based and one-based coordinates. |
| sample_sparse_tensor | samples approximately equally spaced entries from a sparse text or GZIP file and saves the sample in text and NumPy formats. |

|**Critical**|  |
|---|---|
|  | contains the performance-critical numerical routines, including Numba-compiled kernels for tensor contractions, residuals, unfoldings and the dGN algorithm, as well as the sparse fiber grouping, external sorting and implicit Gram matrix products used in compression. |

|**Display**|  |
|---|---|
| showtens | displays a third order tensor by its frontal slices. |
| infotens | displays information about a tensor, including rank estimation. |
| rank1_plot | generates images of the frontal slices of rank-one terms of a CPD. |
| rank_progress | plots partial sums of the rank-one terms of a CPD for a selected slice. |
| test_tensors | tests different CPD configurations against a collection of tensors. |
| show_options | displays the options used in a CPD computation. |

|**GaussNewton**|  |
|---|---|
| dGN | computes a rank-*R* approximation using the damped Gauss-Newton algorithm. |
| cg | implements the conjugate gradient algorithm specialized to the CPD problem. |
| compute_grad | computes the gradient of the CPD least-squares objective. |
| gramians | computes Gram matrices of the factors and their Hadamard products. |
| matvec | computes the product of the Gauss-Newton matrix with a vector. |
| hessian | constructs the approximate Hessian matrix of the error function. |
| regularization | computes the diagonal Tikhonov regularization matrix for the inner algorithm. |
| precond | computes the diagonal preconditioner for the conjugate gradient algorithm. |

|**Alternating_Least_Squares**|  |
|---|---|
| als | computes a rank-*R* approximation using alternating least squares. |
| als_iteration | performs one ALS iteration using partial contractions of two groups of tensor modes. |

|**Initialization**|  |
|---|---|
| starting_point | generates the starting point for the CPD iterations. The choices are `random`, `smart_random`, `smart` or user-supplied factor matrices. |
| smart_random | selects an initialization from random candidates constructed using the MLSVD core. |
| smart | constructs an initialization using the entries of the MLSVD core with largest absolute values. |
| argsort_abs | computes a stable descending ordering of array entries by absolute value, with a memory-efficient approach for large arrays. |

|**MultilinearAlgebra**|  |
|---|---|
| multilin_mult | performs multilinear multiplication of a dense tensor by a list of matrices. |
| multilin_mult_cpd | performs multilinear multiplication directly on the factor matrices of a CPD. |
| sparse_multilin_mult | performs multilinear multiplication of a sparse tensor. |
| sparse_multilin_mult_out_of_core | performs multilinear multiplication of a disk-backed sparse tensor, constructing the dense core in blocks. |
| multirank_approx | computes an approximation of **T** with prescribed multilinear rank (R1, ..., RL) by truncating its MLSVD. |
| kronecker | computes the Kronecker product of two matrices. |
| khatri_rao | computes the Khatri-Rao product of two matrices. |
| khatri_rao_factors | computes the Khatri-Rao product of a list of factor matrices. |
| hadamard | computes the Hadamard product of square matrices. |
| hadamard_rect | computes the Hadamard product of rectangular matrices. |
| sparse_dot | computes the Gram matrix of a sparse matrix in CSR format. |
| compute_error | computes the relative error of an MLSVD approximation. |
| sparse_cpd_error | computes the full relative CPD error of a sparse tensor, including its zero entries, using the factor Gram matrices. |
| cond | computes the geometric condition number of a CPD. This operation may require a considerable amount of memory. |
| rank1_terms_list | computes the individual rank-one terms of a CPD as multidimensional arrays. |
| forward_error | estimates the forward error between two CPDs by matching their rank-one terms under permutations. |

|**TensorLearning**|  |
|---|---|
| normalization | normalizes a dataset. |
| pca | performs principal component analysis of a dataset. |
| prepare_data | prepares input data for the CPD-based learning model. |
| init_W | generates initial factor matrices for the CPD-based model. |
| cpd_train | trains a CPD-based classification model by gradient descent. |
| cpd_test | evaluates a trained CPD-based classification model on test data. |
| cpd_predictions | computes predictions for new inputs using a trained CPD-based model. |
| simplify_model | reduces the rank of the tensors representing the weights of a trained model. |
| data2tens | organizes labeled samples into a third order tensor, with samples grouped by class. |
| mlsvd_train | constructs a classification model based on the MLSVD of the training tensor. |
| mlsvd_test | evaluates a trained MLSVD-based classification model on test data. |
| mlsvd_predictions | computes predictions for new inputs using a trained MLSVD-based model. |

## :fox_face: Author

* Felipe B. Diniz: https://github.com/felipebottega
* Contact email: felipebottega@gmail.com
* Linkedin: https://www.linkedin.com/in/felipe-diniz-4a212163/?locale=en_US
* Kaggle: https://www.kaggle.com/felipebottega

## :fox_face: License

This project is licensed under the GNU GENERAL PUBLIC LICENSE - see the [LICENSE.md](https://github.com/felipebottega/Tensor-Fox/blob/master/LICENSE) file for details.
    

## :fox_face: References

 1) V. de Silva, and L.-H. Lim, *Tensor Rank and the Ill-Posedness of the Best Low-Rank Approximation Problem*, SIAM Journal on Matrix Analysis and Applications, 30 (2008), pp. 1084-1127. 
 2) P. Comon, X. Luciani, and A. L. F. de Almeida, *Tensor Decompositions, Alternating Least Squares and other Tales*, Journal of Chemometrics, Wiley, 2009.   
 3) T. G. Kolda and B. W. Bader, *Tensor Decompositions and Applications*, SIAM Review, 51:3, in press (2009).   
 4) J. M. Landsberg, *Tensors: Geometry and Applications*, AMS, Providence, RI, 2012.   
 5) B. Savas, and Lars Eldén, *Handwritten Digit Classification Using Higher Order Singular Value Decomposition*, Pattern Recognition Society, vol. 40, no. 3, pp. 993-1003, 2007.
 6) C. J. Hillar, and L.-H. Lim. *Most tensor problems are NP-hard*, Journal of the ACM, 60(6):45:1-45:39, November 2013. ISSN 0004-5411. doi: 10.1145/2512329.
 7) A. Shashua, and T. Hazan, *Non-negative Tensor Factorization with Applications to Statistics and Computer Vision*, Proceedings of the 22nd International Conference on Machine Learning (ICML), 22 (2005), pp. 792-799.
 8) S. Rabanser, O. Shchur, and S. Günnemann, *Introduction to Tensor Decompositions and their Applications in Machine Learning*, arXiv:1711.10781v1 (2017). 
 9) A. H. Phan, P. Tichavsky, and A. Cichoki, *Low Complexity Damped Gauss-Newton Algorithm for CANDECOMP/PARAFAC*, SIAM Journal on Matrix Analysis and Applications, 34 (1), 126-147 (2013).
 10) L. De Lathauwer, B. De Moor, and J. Vandewalle, *A Multilinear Singular Value Decomposition*, SIAM J. Matrix Anal. Appl., 21 (2000), pp. 1253-1278.
 11) F. Bottega Diniz, PhD Thesis, https://www.pgmat.im.ufrj.br/index.php/pt-br/teses-e-dissertacoes/teses/2019-1/281-tensor-decompositions-and-algorithms-with-applications-to-tensor-learning/file
 12) Tensorlab - https://www.tensorlab.net/
 13) Tensor Toolbox - http://www.sandia.gov/~tgkolda/TensorToolbox/
 14) Tensorly - https://github.com/tensorly/
 15) TensorBox - https://github.com/phananhhuy/TensorBox
