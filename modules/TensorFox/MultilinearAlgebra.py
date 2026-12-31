"""
 Multilinear Algebra Module
 ==========================
 All relevant functions of the classical multilinear algebra are described and implemented in this module.

 References
 ==========

 - C. J. Hillar, and L.-H. Lim. Most tensor problems are NP-hard, Journal of the ACM, 60(6):45:1-45:39, November 2013.
   ISSN 0004-5411. doi: 10.1145/2512329.

 - P. Breiding and N. Vannieuwenhoven, A Riemannian Trust Region Method for the Canonical Tensor Rank Approximation
   Problem, SIAM J. Optim., 28(3), 2435-2465.

 - P. Breiding and N. Vannieuwenhoven, The Condition Number of Join Decompositions, arXiv:1611.08117v3 (2018).
 
 - Felipe B. D., Tensor Decompositions and Algorithms, with Applications to Tensor Learning, PdG Thesis, arXiv:2110.05997 (2019).

"""

# Python modules
import os
import sys
import time
import math
import psutil
import numpy as np
from numpy import dot, zeros, empty, float64, array, sort, ceil, identity, argmax, inf, sqrt, arange
from numpy.linalg import norm, svd
import scipy as scp
from functools import lru_cache
from scipy.sparse import csr_matrix, coo_matrix
from numba import njit, prange, get_num_threads
from contextlib import ExitStack
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

# Tensor Fox modules
import TensorFox.Auxiliar as aux
import TensorFox.Compression as cmpr
import TensorFox.Conversion as cnv
import TensorFox.Critical as crt


SPARSE_CORE_BLOCK_SIZE = 2000000

# Conservative cost model for the adaptive sparse core contraction (plan_guarded).
# Costs are approximate multiply-add equivalents, not measured execution times.
_CORE_PLAN_CALL_COST = 600000
_CORE_PLAN_SORT_COST = 12.0
_CORE_PLAN_MARGIN = 1.35

# The adaptive core selects the original gather or a factorized Kronecker
# contraction, using at most four workers and only powers of two.
_CORE_AUTO_CALIBRATION_SECONDS = 0.03
_CORE_AUTO_CALIBRATION_REPEATS = 3
_CORE_AUTO_RESERVOIR = 160
_CORE_AUTO_MAX_SCAN = 8_000_000
_CORE_AUTO_MAX_WINDOWS = 6
_CORE_AUTO_TOLERANCE = 0.02


def multilin_mult_cpd(U, W, dims):
    """    
    Performs the multilinear multiplication (U[0],...,U[L-1])*(W[0], ..., W[L-1])*I = (U[0]*W[0],...,U[L-1]*W[L-1])*I, 
    where I.shape = dims = (W[0].shape[1],...,W[L-1].shape[1]) are the size of the columns of the W's.

    Parameters
    ----------
    U : list of 2-D arrays

    W : list of 2-D arrays

    dims : list of ints

    Returns
    -------
    S : float array
        S is the resulting multidimensional of the mentioned multiplication.
    """

    L = len(dims)
    # dims_out are the dimensions of the output tensor.
    dims_out = [] 
    W_new = []
    
    for l in range(L):
        W_new.append( dot(U[l], W[l]) )
        dims_out.append(W_new[l].shape[0])
    
    S = cnv.cpd2tens(W_new)
    return S


def multilin_mult(UT, T1, dims):
    """    
    Performs the multilinear multiplication (U[0]^T,...,U[L-1]^T)*T, where U[i]^T is the transpose of U[i], 
    dims = T.shape. We need the first unfolding T1 of T to start the computations. To understand better why
    the method to obtain S works you can read example 2.1.13 in the PhD Thesis mentioned above. 

    Parameters
    ----------
    UT : list of 2-D arrays

    T1 : 2-D array
        First unfolding of T.

    dims : list of ints
        Dimension of T.

    Returns
    -------
    S : float array
        S is the resulting multidimensional of the multilinear multiplication (U[0]^T,...,U[L-1]^T)*T.
    """

    L = len(dims)
    S_dims = list(dims)
    
    unfolding1 = T1    
    for l in range(L):
        unfolding2 = dot(UT[l], unfolding1)
        # Update the current dimension of S_dims.
        S_dims[l] = UT[l].shape[0]
        S = empty(S_dims)
        S = cnv.foldback(unfolding2, S_dims, l+1)
        if l < L-1:            
            unfolding1 = cnv.unfold(S, l+2)
        else:
            return S

            
def sparse_multilin_mult(UT, data, idxs, dims, profile=False):
    """
    Performs the multilinear multiplication (U[0]^T,...,U[L-1]^T)*T, where U[i]^T is the transpose of U[i], 
    dims = T.shape and T is sparse. 

    Parameters
    ----------
    U : list of 2-D arrays

    data : float 1-D arrays
        data[i] is the nonzero value of the tensor T at index idxs[i, :].

    idxs : int 2-D array
        Let nnz be the number of nonzero entries of the tensor T. Then idxs is an array of shape (nnz, L) such that
        idxs[i, :] is the index of the i-th nonzero entry.

    dims : list or tuple
        The dimensions (shape) of the tensor T.

    Returns
    -------
    S : float array
        S is the resulting multidimensional array of the multilinear multiplication (U[0]^T,...,U[L-1]^T)*T.
    """

    L = len(dims)
    dims_out = [UT[l].shape[0] for l in range(L)]
    S = empty(dims_out, dtype=float64)
    return crt.sparse_multilin_mult_grouped(UT, data, idxs, S, profile=profile)


def multirank_approx(T, multi_rank, options):
    """
    This function computes an approximation of T with multilinear rank = multi_rank. Truncation the core tensor of the
    MLSVD doesn't gives the best low multirank approximation, but gives very good approximations.
    
    Parameters
    ----------
    T : float array

    multi_rank : list of int
        The desired low multilinear rank.
        
    Returns
    -------
    T_approx : float array
        The approximating tensor with multilinear rank = multi_rank.
    """
    
    # Compute dimensions and norm of T.
    dims = T.shape
    sorted_dims = sort(array(dims))
    L = len(dims)
    Tsize = norm(T)
    
    # Compute truncated MLSVD of T.
    options = aux.make_options(options)
    options.display = 0
    options.trunc_dims = multi_rank
    R_gen = int(ceil( multiply_dims(sorted_dims)/(np.sum(sorted_dims) - L + 1) ))
    S, U, sigmas, _ = cmpr.mlsvd(T, R_gen, option=options, Tsize=Tsize)
    if U is None:
        return S.copy()

    # Construct the corresponding tensor T_approx.
    S1 = cnv.unfold(S, 1)
    T_approx = multilin_mult(U, S1, multi_rank)
    
    return T_approx


@njit(nogil=True)
def kronecker(A, B):
    """
    Computes the Kronecker product between A and B. We must have M.shape = (a1*b1, a2*b2), where A.shape = (a1, a2) and 
    B.shape = (b1, b2). 
    """

    a1, a2 = A.shape
    b1, b2 = B.shape
    M = empty((a1*b1, a2*b2), dtype=float64)
    
    for i in range(a1):
        for j in range(a2):
            M[i*b1: (i+1)*b1, j*b2: (j+1)*b2] = A[i, j]*B

    return M


@njit(nogil=True, parallel=True)
def khatri_rao(A, B, M):
    """
    Computes the Khatri-Rao product between A and B. We must have M.shape = (a1*b1, a2), where A.shape = (a1, a2) and 
    B.shape = (b1, b2), with a2 == b2. This function makes the computation of A ⊙ B row by row, starting at the top.
    """

    a1, a2 = A.shape
    b1, b2 = B.shape
    
    for i in prange(a1):
        M[i*b1:(i+1)*b1, :] = khatri_rao_inner_computations(A, B, M, i, b1, b2)

    return M 


@njit(nogil=True)
def khatri_rao_inner_computations(A, B, M, i, b1, b2):
    """
    Computes A[i, :]*B.
    """

    for k in range(b1):
        for j in range(b2):
            M[i*b1 + k, j] = A[i, j]*B[k, j]

    return M[i*b1: (i+1)*b1, :]


@njit(nogil=True)
def hadamard(A, B, M):
    """
    Computes M = A * B, where * is the Hadamard product. Since all Hadamard products in this context are between R x R
    matrices, we assume this without verifications.
    """

    R = A.shape[0]
    
    for r in range(R):
        for rr in range(R):
            M[r, rr] = A[r, rr]*B[r, rr]

    return M

    
@njit(nogil=True)
def hadamard_rect(A, B, M):
    """
    Hadamard for rectangular matrices.
    """
    
    nrows, ncols = A.shape

    for i in range(nrows):
        for j in range(ncols):
            M[i, j] = A[i, j] * B[i, j]

    return M


def cond(factors):
    """
    Computes the geometric condition number of 'factors', where factors is a list with the factor matrices of some CPD.
    Warning: this function requires a lot of memory.
    """

    def trd_jacobian(A):
        """
        Computes the derivative of the map S^r -> s_r(S).
        """

        L = len(A)
        dims = array([A[i].shape[0] for i in range(L)])
        N = 1 + np.sum(dims - 1)
        r = A[0].shape[1]
        Pi = multiply_dims(dims)
        Sigma = 1 + np.sum(dims - 1)

        idxSet = zeros((L - 1, r))
        for k in range(1, L):
            idxSet[k - 1, :] = argmax(np.abs(A[k]), 0)

        J = zeros((Pi, r * Sigma))
        off = 0
        for i in range(r):
            F = [np.matlib.repmat(scp.linalg.orth(A[j][:, i].reshape(A[j].shape[0], 1)), 1, dims[0]) for j in range(L)]
            F[0] = identity(dims[0])
            F_inverse = [F[i] for i in reversed(range(L))]
            G = khatri_rao_factors(F_inverse)
            J[:, off: off + dims[0]] = G
            off = off + dims[0]

            for k in range(1, L):
                F = [np.matlib.repmat(scp.linalg.orth(A[j][:, i].reshape(A[j].shape[0], 1)), 1, dims[k] - 1) for j in
                     range(L)]
                I = identity(dims[k])
                ri = int(idxSet[k - 1, i])
                cols1 = [i for i in range(ri)]
                cols2 = [i for i in range(ri + 1, dims[k])]
                F[k] = I[:, cols1 + cols2]
                F_inverse = [F[i] for i in reversed(range(L))]
                G = khatri_rao_factors(F_inverse)
                J[:, off: off + dims[k] - 1] = G
                off = off + dims[k] - 1

            u, s, vt = svd(J[:, off - N:off], full_matrices=False)
            J[:, off - N:off] = u

        return J

    L = len(factors)
    dims = array([factors[l].shape[0] for l in range(L)])
    R = factors[0].shape[1]

    # Verify if current rank is bigger than the generic rank of the space.
    P = multiply_dims(dims)
    S = R * (1 + np.sum(dims - 1))
    if P < S:
        cN = inf
        return cN

    J = trd_jacobian(factors)
    u, s, vt = svd(J, full_matrices=False)
    cN = s[-1] ** (-1)

    return cN


def khatri_rao_factors(factors):
    """
    Computes the Khatri-Rao products W^(1) ⊙ W^(2) ⊙ ... ⊙ W^(L) between the factor matrices.
    """

    L = len(factors)
    A = factors[0]
    for l in range(1, L):
        m, R = factors[l].shape
        B = zeros((m * A.shape[0], R))
        B = khatri_rao(A, factors[l], B)
        A = B

    return B


def compute_error(T, Tsize, S, U, dims, use_multilin_mult=False):
    """
    Compute relative error between T and (U_1,...,U_L)*S, where dims is the shape of S. 
    In the sparse case and big tensors, the functions uses the fast method: the squared relative error equals 
    (‖T‖^2 - ‖S‖^2)/‖T‖^2 for orthonormal compression factors.
    """

    if use_multilin_mult:
        S1 = cnv.unfold(S, 1)
        T_compress = multilin_mult(U, S1, dims)
        error = norm(T - T_compress)/Tsize
        return error

    # T is sparse.
    if type(T) == list:
        error = np.sqrt(max(0.0, (Tsize**2 - np.linalg.norm(S)**2)/Tsize**2))
    # T is dense.
    else:
        if multiply_dims(dims) < 10**6:
            S1 = cnv.unfold(S, 1)
            T_compress = multilin_mult(U, S1, dims)
            error = norm(T - T_compress)/Tsize
        else:
            error = np.sqrt(max(0.0, (Tsize**2 - np.linalg.norm(S)**2)/Tsize**2))

    return error


def sparse_cpd_error(data, idxs, dims, Tsize, factors):
    # Compute approximations at the nonzero entries.
    data_approx = cnv.cpd2sparsetens(factors, idxs, dims)

    # Compute the squared norm of the CPD.
    R = factors[0].shape[1]
    G = np.ones((R, R))
    for A in factors:
        G *= A.T @ A

    # Compute the full relative error.
    error_sq = Tsize**2 + np.sum(G) - 2*np.dot(data, data_approx)
    return np.sqrt(max(0.0, error_sq))/Tsize


def rank1_terms_list(factors):
    """
    Compute each rank 1 term, as a multidimensional array, of the CPD. Let T be the corresponding the tensor, in
    coordinates, of thr CPD given by factors, and let rank1_terms = [T_1, T_2, ..., T_R] be the output of this function.
    Then we have that T_1 + T_2 + ... + T_R = T.

    Parameters
    ----------
    factors : list of float 2-D ndarrays with shape (dims[i], R) each
        The CPD factors of some tensor.

    Returns
    -------
    rank1_terms : list of float ndarrays
        Each tensor rank1_terms[r] is the r-th rank-1 term of the given CPD.
    """

    R = factors[0].shape[1]
    L = len(factors)
    rank1_terms = []

    for r in range(R):
        vectors = []
        for l in range(L):
            # vectors[l] = [w_r^(1),w_r^(2),...,w_r^(L)], which represents w_r^(1) ⊗ w_r^(2) ⊗ ... ⊗ w_r^(L).
            v = factors[l][:, r]
            vectors.append(v.reshape(v.size, 1))
        term = cnv.cpd2tens(vectors)
        rank1_terms.append(term)

    return rank1_terms


@njit(nogil=True, parallel=True)
def rank1(X, Y, Z, m, n, R, k):
    """
    Computes the k-th slice of each rank 1 term of the CPD given by X, Y, Z.  By doing this for all R terms we have a
    tensor with R slices, each one representing a rank-1 term of the original CPD.

    Parameters
    ----------
    X, Y, Z : 2-D float array
        The CPD factors of some third order tensor.

    m, n, p, R : int

    k : int
        Slice we want to compute.

    Returns
    -------
    rank1_slices : 3-D float array
        Each matrix rank1_slices[:, :, l] is the k-th slice associated with the l-th factor in the CPD of some tensor.
    """

    # Each frontal slice of rank1_slices is the coordinate representation of a
    # rank one term of the CPD given by (X,Y,Z)*Lambda.
    rank1_slices = zeros((m, n, R), dtype=float64)

    for r in prange(R):
        for i in range(m):
            for j in range(n):
                rank1_slices[i, j, r] = X[i, r] * Y[j, r] * Z[k, r]

    return rank1_slices


def forward_error(orig_factors, approx_factors):
    """
    Let T = T_1 + T_2 + ... + T_R be the decomposition of T as sum of rank-1 terms and let
    T_approx = T_approx_1 + T_approx_2 + ... + T_approx_R be the decomposition of T_approx as sum of R terms. Supposedly
    T_approx is obtained after the cpd function call. The ordering of the rank-1 terms of T_approx can be permuted freely
    without changing the tensor. While ‖cpd2tens(T) - cpd2tens(T_approx)‖ is the backward error of the CPD computation
    problem, we have that min_s sqrt( ‖T_1 - T_approx_s(1)‖^2 + ... + ‖T_R - T_approx_s(R)‖^2 ) is the forward error of
    the problem, where s is an element of the permutation group S_R.

    Parameters
    ----------
    orig_factors : list of arrays
        The elements of the list are the factor matrices of the original tensor.

    approx_factors : list of arrays
        The elements of the list are the factor matrices of the approximated tensor.

    Returns
    -------
    best_error : float
        Relative error of the best permutation found.

    best_factors : list
        List with the new factor matrices of the best permutation.

    best_s : list
        The indexes of the best permutation found.
    """

    R = orig_factors[0].shape[1]
    L = len(orig_factors)
    orig_rank1 = rank1_terms_list(orig_factors)
    approx_rank1 = rank1_terms_list(approx_factors)

    best_forward_error, s = search_forward_error(tuple(orig_rank1), tuple(approx_rank1), R)

    # Rearrange approx_factors with the best permutation found.
    new_factors = [approx_factors[l][:, s] for l in range(L)]

    return best_forward_error, new_factors, s


def search_forward_error(orig_rank1, approx_rank1, R):
    """
    Auxiliary function for the function forward_error.
    """
    
    best_error = 0
    best_s = arange(R)
    idx = []
    for r in range(R):
        f_error = inf
        for rr in range(len(approx_rank1)):
            if (rr not in idx) and (norm(orig_rank1[r] - approx_rank1[rr]) < f_error):
                best_s[r] = rr
                f_error = norm(orig_rank1[r] - approx_rank1[rr])
        idx.append(best_s[r])
        best_error += f_error**2
    best_error = sqrt(best_error)

    return best_error, best_s


def cpd_error_lower_bound(S, R):
    """
    Compute a lower bound for the relative error of a rank-R CPD using the Eckart-Young theorem on each tensor unfolding.

    Parameters
    ----------
    S : float array
        Tensor to be approximated.

    R : int
        CPD rank.

    Returns
    -------
    lower_bound : float
        Lower bound for the relative CPD error.

    bounds : float 1-D array
        Lower bounds associated with each tensor mode.
    """

    L = S.ndim
    bounds = np.zeros(L)

    for l in range(L):
        if S.shape[l] <= R:
            continue

        Sl = np.moveaxis(S, l, 0).reshape(S.shape[l], -1)
        G = Sl @ Sl.T
        del Sl

        eigenvalues = np.linalg.eigvalsh(G)
        del G

        eigenvalues = np.maximum(eigenvalues, 0.0)

        bounds[l] = np.sqrt(np.sum(eigenvalues[:-R]) / np.sum(eigenvalues))

    lower_bound = np.max(bounds)

    return lower_bound, bounds


def estimate_cpd_error(Tsize, sigmas, R, dims):
    """
    Estimates the lower bound for the relative error of a rank-R CPD using the singular values computed during the 
    MLSVD. This estimate is not a rigorous lower bound when sequential compression or approximate SVDs are used.
    Numerical cancellation may produce inaccurate estimates near the square root of machine precision.

    Parameters
    ----------
    Tsize : float
        Frobenius norm of the original tensor.

    sigmas : list
        Singular values computed for each mode during the MLSVD.

    R : int
        CPD rank.

    dims : tuple, list or array
        Dimensions of the original tensor.

    Returns
    -------
    error : float
        Estimated lower bound for the relative CPD error. Returns NaN if insufficient singular values are available.
    """

    if Tsize == 0:
        return 0.0

    error = np.nan
    size = multiply_dims(dims)

    for l, sigma in enumerate(sigmas):
        # Maximum number of singular values of the unfolding.
        q = min(int(dims[l]), size // int(dims[l]))

        # The unfolding admits an exact rank-R approximation.
        if R >= q:
            e = 0.0
        # Estimate the error from the captured energy.
        elif len(sigma) >= R and np.all(np.isfinite(sigma[:R])):
            e = np.sqrt(max(0.0, 1.0 - np.sum((sigma[:R] / Tsize)**2)))
        else:
            continue

        # Keep the largest estimate among all modes.
        if np.isnan(error) or e > error:
            error = e

    return error


def sparse_dot(A):
    """
    Computes the Gram matrix G = A * A.T, where A is a sparse CSR matrix.

    Before performing the multiplication, the function removes all empty columns of A by remapping the indices of its
    nonzero entries to a consecutive range. This produces a smaller matrix B such that B * B.T = A * A.T.

    This compression is particularly useful for sparse tensor unfoldings, which may have an extremely large number of 
    columns but relatively few nonzero entries. By eliminating empty columns, the function avoids excessive memory 
    allocation during SciPy's sparse matrix multiplication.

    The resulting Gram matrix is returned in CSR format, preserving its sparsity. However, the Gram matrix itself may 
    be dense if many rows of A share nonzero column positions. In that case, memory consumption can still grow 
    quadratically with the number of rows.

    Parameters
    ----------
    A : csr matrix
        Sparse matrix of shape (m, n).

    Returns
    -------
    G : csr matrix
        Gram matrix of shape (m, m), equal to A * A.T.
    """

    # Remove empty columns by remapping their indices.
    unique_cols, cols = np.unique(A.indices, return_inverse=True)

    B = csr_matrix((A.data, cols, A.indptr), shape=(A.shape[0], len(unique_cols)))

    # Compute the Gram matrix.
    G = B.dot(B.T).tocsr()

    return G
    

def multiply_dims(dims):
    """
    This function returns the product of the dimensions of a tensor.
    """

    x = 1
    for dim in dims:
        x *= int(dim)

    return x


@njit
def accumulate_sparse_core(core, data, idxs, U, ordering, first_offset=0):
    """
    Accumulate sparse entries into a dense compressed tensor, reusing partial products.

    Parameters
    ----------
    core : float array
        Dense core updated in place.

    data : float 1-D array
        Values of one block of nonzeros.

    idxs : integer 2-D array
        Coordinates of the same block in the original mode order.

    U : list of float 2-D arrays
        Transposed compression matrices in logical mode order.

    ordering : integer 1-D array
        Index columns corresponding to the logical modes.

    first_offset : int
        Starting row of the first compression mode for a disjoint output slab.
    """

    shape = np.array(core.shape)
    L = len(shape)
    flat = core.ravel()

    offsets = np.zeros(L+1, dtype=np.int64)
    for l in range(L):
        offsets[l+1] = offsets[l]+shape[l]
    selected = np.empty(offsets[L], dtype=np.float64)
    digits = np.zeros(L, dtype=np.int64)
    prefix = np.empty(L, dtype=np.float64)

    last = shape[L-1]
    nouter = len(flat) // last

    for k in range(len(data)):

        # Gather the compression coefficients for this sparse entry.
        for l in range(L):
            col = idxs[k, ordering[l]]
            for j in range(shape[l]):
                selected[offsets[l]+j] = U[l][j + (first_offset if l == 0 else 0), col]

        # Initialize the multidimensional coordinates and partial products.
        for l in range(L-1):
            digits[l] = 0

        prefix[0] = float(data[k])

        for l in range(L-1):
            prefix[l+1] = prefix[l] * selected[offsets[l]]

        # Accumulate the outer product into the core.
        for outer in range(nouter):

            a = prefix[L-1]
            base = outer * last

            for j in range(last):
                flat[base+j] += a * selected[offsets[L-1]+j]

            # Advance the coordinates, updating only affected products.
            for l in range(L-2, -1, -1):
                digits[l] += 1

                if digits[l] < shape[l]:
                    for m in range(l, L-1):
                        prefix[m+1] = prefix[m] * selected[offsets[m]+digits[m]]
                    break

                digits[l] = 0


@njit(nogil=True, parallel=True)
def accumulate_sparse_core_parallel(core, data, idxs, U, ordering, workers):
    """
    Accumulate disjoint output slabs without replicating the dense core.
    """

    for t in prange(workers):
        first = t*core.shape[0]//workers
        last = (t+1)*core.shape[0]//workers
        accumulate_sparse_core(core[first:last], data, idxs, U, ordering, first)


def fragmented_core_slices(idxs, free_column, free_dim, block_size, ranks, free_mode=None):
    """
    Check whether reusing a sorted file can eliminate substantial repeated slice contractions.
    Inspect adjacent input windows at the beginning, middle and end. A globally grouped input has at most one
    common slice across a boundary. Reuse is worthwhile when the estimated saved dense core updates in a sampled
    pair exceed an estimate of the intermediate compound-row work for that pair. This is a conservative work estimate,
    not a prediction of elapsed time. Also extrapolate the sampled group counts when repeated slices may be far
    apart rather than in adjacent windows. All reads and coordinate arrays are bounded by the input window.
    """

    n = len(idxs)
    if n <= block_size or min(ranks) <= 0:
        return False
    nblocks = (n+block_size-1)//block_size
    boundaries = sorted({1, nblocks//2, nblocks-1})
    core_size = multiply_dims(ranks)
    # Compound ranks, rather than a single mode rank, bound the cost of the intermediate rows.
    # The free logical mode is provided independently of the physical coordinate column.
    if free_mode is None:
        free_mode = min(range(len(ranks)), key=lambda j: ranks[j])
    _, _, pa, pb = core_partition([j for j in range(len(ranks)) if j != free_mode], ranks)
    row_cost = max(pa, pb)
    counts, ranges = {}, {}
    with ExitStack() as stack:
        source = crt.sparse_norm_source(idxs, stack)
        for boundary in boundaries:
            mid = boundary*block_size
            end = min(n, mid+block_size)
            with crt.sparse_norm_block(idxs, source, mid-block_size, mid) as coords:
                left = np.unique(coords[:, free_column])
                del coords
            with crt.sparse_norm_block(idxs, source, mid, end) as coords:
                right = np.unique(coords[:, free_column])
                del coords
            counts[boundary-1], counts[boundary] = len(left), len(right)
            ranges[boundary-1], ranges[boundary] = (left[0], left[-1]), (right[0], right[-1])
            if left[-1] <= right[0] or right[-1] <= left[0]:
                # At most one shared slice, even if the original file is ordered in reverse.
                continue
            shared = len(np.intersect1d(left, right, assume_unique=True))
            if max(0, shared-1)*core_size >= (block_size+end-mid)*row_cost:
                return True
    # Ordered, disjoint sampled ranges are evidence against fragmentation. Otherwise the sampled group count
    # estimates how many groups the original contraction will process, even if repeats are not adjacent.
    ordered_ranges = [ranges[j] for j in sorted(ranges)]
    if (all(a[1] <= b[0] for a, b in zip(ordered_ranges, ordered_ranges[1:])) or
            all(a[0] >= b[1] for a, b in zip(ordered_ranges, ordered_ranges[1:]))):
        return False
    # The sorted path processes at most free_dim distinct slices, plus one split at each block boundary.
    # Use integer arithmetic and the original mode dimension as a conservative bound on distinct slices.
    saved = sum(counts.values())*nblocks - (int(free_dim)+nblocks-1)*len(counts)
    return saved > 0 and saved*core_size >= n*row_cost*len(counts)


def core_partition(modes, ranks):
    """
    Balance the products of retained ranks on the two sides of a contraction.
    """

    a, b = [], []
    pa = pb = 1
    for j in sorted(modes, key=lambda j: (-ranks[j], j)):
        if pa <= pb:
            a.append(j)
            pa *= ranks[j]
        else:
            b.append(j)
            pb *= ranks[j]
    return a, b, pa, pb


def core_workspace(available, data, idxs, L, block_size):
    """
    Reserve separate budgets for input blocks and contraction intermediates.
    """

    budget = min(2*1024**3, int(max(0, available)*0.1))
    if budget < 4096:
        return budget, 0, 0
    sparse_budget = min(512*1024**2, budget//3)
    # Include mapped pages, coordinate copies, sorting and np.unique workspace.
    row_bytes = 192 + L*(3*idxs.dtype.itemsize+24) + 3*data.dtype.itemsize
    window = min(int(block_size), max(1, sparse_budget//row_bytes))
    return budget, window, budget-sparse_budget


def core_grouping_worthwhile(idxs, free_column, window):
    """
    Estimate whether enough entries share a slice to amortize grouping.
    """

    if len(idxs) == 0 or window < 1:
        return False
    n = len(idxs)
    width = min(n, window)
    # The full window is used, not a small random sample that changes occupancy.
    groups = total = 0
    with ExitStack() as stack:
        source = crt.sparse_norm_source(idxs, stack)
        for lo in sorted({0, (n-width)//2, n-width}):
            with crt.sparse_norm_block(idxs, source, lo, lo+width) as coords:
                groups += len(np.unique(coords[:, free_column]))
                total += len(coords)
                del coords
    return total >= 8*groups


@njit(nogil=True, fastmath={'contract'})
def core_scatter_factor(out, values, inverse, factor, columns, first):
    """
    Accumulate a sparse-times-dense product without constructing CSR matrices.
    """

    for k in range(len(values)):
        i = inverse[k]
        c = columns[k]
        v = np.float64(values[k])

        for j in range(out.shape[1]):
            out[i, j] += v*np.float64(factor[c, first+j])


@njit(nogil=True, fastmath={'contract'})
def core_scatter_rows(out, values, inverse, rows):
    for k in range(len(values)):
        i = inverse[k]
        v = np.float64(values[k])

        for j in range(rows.shape[1]):
            out[i, j] += v*rows[k, j]


def core_product_rows(U, coords, modes, ranks, first, last, full, matrices):
    if not modes:
        return np.ones((len(coords), 1), dtype=np.float64)
    if len(modes) == 1:
        j = modes[0]
        return np.asarray(U[j][coords[:, j], first:last], dtype=np.float64)
    if first != 0 or last != full:
        # Gather only the requested columns of the Kronecker product.
        q = np.arange(first, last, dtype=np.int64)
        p = np.ones((len(coords), last-first), dtype=np.float64)
        for j in reversed(modes):
            digits = q % ranks[j]
            q //= ranks[j]
            p *= U[j][coords[:, j, None], digits[None, :]]
        return p
    p = np.asarray(U[modes[0]][coords[:, modes[0]]], dtype=np.float64)
    for j in modes[1:]:
        p = (p[:, :, None]*U[j][coords[:, j], None, :]).reshape(len(coords), -1)
    return p


def core_factorized_rows(U, coords, modes, ranks, first, last, full, out=None):
    """
    Gather Kronecker-product columns without materializing every intermediate product.
    Factor the last mode out of the compound column indices, then multiply its
    rows into the corresponding prefix blocks. This also handles partial rank tiles.

    Parameters
    ----------
    U : list of float 2-D arrays
        Factor matrices in logical mode order, with shape (dims[l], ranks[l]).

    coords : 2-D integer array
        Logical coordinates of the rows being contracted.

    modes : sequence of ints
        Modes contributing to the compound Kronecker product.

    ranks : sequence of ints
        Retained multilinear ranks in logical mode order.

    first, last : ints
        Half-open interval of compound columns to gather.

    full : int
        Full compound rank of modes.

    out : float 2-D array or None
        Optional preallocated output, useful when independent row ranges are filled
        by multiple workers. If None, the output is allocated here.

    Returns
    -------
    out : float 2-D array
        Gathered rows of the requested Kronecker-product tile.
    """

    if len(modes) < 2:
        result = core_product_rows(U, coords, modes, ranks, first, last, full, None)
        if out is not None:
            out[:] = result
            return out
        return result

    n = len(coords)
    width = last-first
    if out is None:
        out = np.empty((n, width), dtype=np.float64)
    last_mode = modes[-1]
    last_rank = int(ranks[last_mode])
    first_prefix = first//last_rank
    q = np.arange(first_prefix, (last-1)//last_rank+1, dtype=np.int64)
    prefix = np.ones((n, len(q)), dtype=np.float64)

    # The prefix is computed once per distinct block of last-mode columns.
    for j in reversed(modes[:-1]):
        digits = q % int(ranks[j])
        q //= int(ranks[j])
        prefix *= U[j][coords[:, j, None], digits[None, :]]

    offset = 0
    head = first % last_rank
    if head:
        count = min(width, last_rank-head)
        np.multiply(prefix[:, :1], U[last_mode][coords[:, last_mode], head:head+count],
                    out=out[:, :count])
        offset = count
    blocks = (width-offset)//last_rank
    if blocks:
        start = (first+offset)//last_rank-first_prefix
        tail = U[last_mode][coords[:, last_mode], :]
        dest = out[:, offset:offset+blocks*last_rank].reshape(n, blocks, last_rank)
        np.multiply(prefix[:, start:start+blocks, None], tail[:, None, :], out=dest)
        offset += blocks*last_rank
    if offset < width:
        start = (first+offset)//last_rank-first_prefix
        np.multiply(prefix[:, start:start+1],
                    U[last_mode][coords[:, last_mode], :width-offset],
                    out=out[:, offset:])
    return out


class _CoreRowsAutoPolicy:
    """
    Dispatch a compound Kronecker gather using calibrated row-size timings.
    The original kernel remains the fallback when no representative samples exist.
    A single thread pool is reused for every gather in one sparse core contraction.
    """

    def __init__(self, pool, U, ranks, workers):
        self.pool = pool
        self.U = U
        self.ranks = ranks
        self.workers = workers
        self.curves = {}
        self.choices = Counter()

    def _candidates(self, rows):
        candidates = [('original', 1)]
        workers = 1
        while workers <= min(self.workers, rows):
            candidates.append(('factorized', workers))
            workers *= 2
        return candidates

    def _evaluate(self, kernel, workers, coords, modes, first, last, full):
        if kernel == 'original':
            return core_product_rows(self.U, coords, modes, self.ranks, first, last, full, None)
        if workers == 1 or len(coords) <= 1:
            return core_factorized_rows(self.U, coords, modes, self.ranks, first, last, full)

        # Distinct output row ranges let NumPy release the GIL during the gathers.
        n = len(coords)
        out = np.empty((n, last-first), dtype=np.float64)
        edges = np.linspace(0, n, min(n, workers)+1, dtype=int)
        tasks = [self.pool.submit(core_factorized_rows, self.U, coords[a:b], modes,
                                  self.ranks, first, last, full, out[a:b])
                 for a, b in zip(edges[:-1], edges[1:]) if a < b]
        for task in tasks:
            task.result()
        return out

    def _timings(self, samples, modes, width, full):
        """Measure all eligible kernels on disjoint, representative coordinate blocks."""

        results = defaultdict(list)
        rng = np.random.default_rng(20261218)
        for coords, first in samples:
            args = (coords, modes, first, first+width, full)
            reference = self._evaluate('original', 1, *args)
            candidates = self._candidates(len(coords))
            functions = {}
            iterations = {}
            for choice in candidates:
                kernel, workers = choice
                fn = lambda k=kernel, w=workers: self._evaluate(k, w, *args)
                np.testing.assert_allclose(fn(), reference, rtol=2e-14, atol=2e-14)
                functions[choice] = fn
                start = time.perf_counter()
                for _ in range(3):
                    fn()
                pilot = max((time.perf_counter()-start)/3, 1e-6)
                iterations[choice] = min(4000, max(1, math.ceil(_CORE_AUTO_CALIBRATION_SECONDS/pilot)))
            measures = defaultdict(list)
            for _ in range(_CORE_AUTO_CALIBRATION_REPEATS):
                shuffled = candidates.copy()
                rng.shuffle(shuffled)
                for choice in shuffled:
                    start = time.perf_counter()
                    for _ in range(iterations[choice]):
                        functions[choice]()
                    measures[choice].append((time.perf_counter()-start)/iterations[choice])
            for choice in candidates:
                results[choice].append(float(np.median(measures[choice])))
        return {choice: float(np.median(times)) for choice, times in results.items()}

    def calibrate(self, idxs, order, dims, a, b, pa, pb, tile_a, tile_b,
                  free_modes, window, entry_window, sorted_records=None,
                  sorted_mode=None, sorted_free=None):
        """
        Sample actual sparse input windows and fit timing curves by modes and rank-tile width.
        Calibration samples share the same grouping and entry-window sizes as the core
        contraction; singleton products require no calibration.
        """

        groups = []
        for modes, full, tile in ((tuple(a), pa, tile_a), (tuple(b), pb, tile_b)):
            if len(modes) < 2:
                continue
            groups.append((modes, full, tile, 0))
            remainder = full % tile
            if remainder:
                groups.append((modes, full, remainder, (full//tile)*tile))
        if not groups:
            return

        rng = np.random.default_rng(20261218)
        # Bound the retained coordinate samples, including large row windows.
        reservoir_cap = min(_CORE_AUTO_RESERVOIR, max(6,
            (16*1024**2)//max(1, entry_window*len(dims)*8*len(groups))))
        reservoir = defaultdict(list)
        extremes = defaultdict(dict)
        seen = defaultdict(int)
        n = len(idxs)
        total_windows = (n+window-1)//window
        if n <= _CORE_AUTO_MAX_SCAN:
            windows = range(total_windows)
        elif total_windows == 1:
            windows = [0]
        else:
            count = min(total_windows, _CORE_AUTO_MAX_WINDOWS)
            middle = rng.choice(np.arange(1, total_windows-1),
                                size=max(0, count-2), replace=False) if total_windows > 2 else []
            windows = sorted(set([0, total_windows-1]+list(middle)))

        def size_bucket(rows):
            for threshold in (16, 32, 64, 128, 256, 512, 1024):
                if rows <= threshold:
                    return threshold
            return 2048

        def store(key, rows, first):
            seen[key] += 1
            k = seen[key]
            items = reservoir[key]
            if len(items) < reservoir_cap:
                items.append((rows.copy(), first))
            else:
                loc = int(rng.integers(k))
                if loc < reservoir_cap:
                    items[loc] = (rows.copy(), first)
            bounds = extremes[key]
            if 'min' not in bounds or len(rows) < len(bounds['min'][0]):
                bounds['min'] = (rows.copy(), first)
            if 'max' not in bounds or len(rows) > len(bounds['max'][0]):
                bounds['max'] = (rows.copy(), first)

        with ExitStack() as stack:
            if sorted_records is not None:
                source = crt.fiber_source(sorted_records, stack)
                other = [int(sorted_free)] + [j for j in range(len(dims))
                                              if j not in (sorted_free, sorted_mode)]
            else:
                source = crt.sparse_norm_source(idxs, stack)
            for block in windows:
                lo = int(block)*window
                hi = min(lo+window, n)
                if sorted_records is not None:
                    with crt.fiber_block(sorted_records, source, lo, hi) as rec:
                        coords = np.empty((len(rec), len(dims)), dtype=rec.dtype['row'])
                        coords[:, sorted_mode] = rec['row']
                        coords[:, other] = rec['key']
                else:
                    with crt.sparse_norm_block(idxs, source, lo, hi) as x:
                        coords = x[:, order].copy()
                if not len(coords):
                    continue
                if free_modes:
                    if len(free_modes) == 1:
                        keys = coords[:, free_modes[0]]
                        if np.any(keys[1:] < keys[:-1]):
                            coords = coords[np.argsort(keys, kind='stable')]
                            keys = coords[:, free_modes[0]]
                        bounds = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1])+1, len(coords)]
                    else:
                        fc = coords[:, free_modes]
                        perm = np.lexsort(tuple(fc[:, j] for j in range(fc.shape[1]-1, -1, -1)))
                        coords = coords[perm]
                        fc = coords[:, free_modes]
                        bounds = np.r_[0, np.flatnonzero(np.any(fc[1:] != fc[:-1], axis=1))+1, len(coords)]
                else:
                    bounds = np.array([0, len(coords)])
                for left, right in zip(bounds[:-1], bounds[1:]):
                    section = coords[int(left):int(right)]
                    for start in range(0, len(section), entry_window):
                        part = section[start:start+entry_window]
                        for modes, full, tile, first in groups:
                            if len(part) >= 32:
                                _, indices = np.unique(part[:, modes], axis=0, return_index=True)
                                rows = part[indices] if len(indices) <= 0.7*len(part) else part
                            else:
                                rows = part
                            key = (modes, tile, size_bucket(len(rows)))
                            store(key, rows, first)
                del coords

        # Sparse reservoirs are discarded after calibration. Retain only short
        # interpolation curves, so no factor-size coordinate copies remain alive.
        begin = time.perf_counter()
        curve_points = defaultdict(list)
        for (modes, tile, bucket), items in sorted(reservoir.items()):
            all_samples = items + list(extremes[(modes, tile, bucket)].values())
            sizes = sorted({len(c) for c, _ in all_samples})
            if len(sizes) <= 3:
                anchors = sizes
            else:
                targets = np.linspace(sizes[0], sizes[-1], 3)
                anchors = sorted({min(sizes, key=lambda v: abs(v-t)) for t in targets})
            used = set()
            full = math.prod(int(self.ranks[j]) for j in modes)
            for target in anchors:
                nearby = sorted(enumerate(all_samples),
                                key=lambda pair: (abs(len(pair[1][0])-target), pair[0]))
                picked = [(i, pair) for i, pair in nearby if i not in used][:2]
                if not picked:
                    continue
                used.update(i for i, pair in picked)
                median_size = int(np.rint(np.median([len(pair[0]) for _, pair in picked])))
                timings = self._timings([pair for _, pair in picked], modes, tile, full)
                curve_points[(modes, tile)].append((median_size, timings))

        for key, anchors in curve_points.items():
            merged = defaultdict(lambda: defaultdict(list))
            for rows, timings in anchors:
                for choice, seconds in timings.items():
                    merged[rows][choice].append(seconds)
            self.curves[key] = [(rows, {choice:float(np.median(vals)) for choice, vals in times.items()})
                                for rows, times in sorted(merged.items())]
        self.calibration_seconds = time.perf_counter()-begin

    def rows(self, coords, modes, first, last, full):
        """Select the fastest measured kernel for the requested compound row size."""

        n = len(coords)
        width = last-first
        anchors = self.curves.get((tuple(modes), width), [])
        predictions = {}
        for choice in self._candidates(n):
            series = sorted((r, times[choice]) for r, times in anchors if choice in times)
            if series:
                sizes, timings = zip(*series)
                predictions[choice] = float(np.interp(n, sizes, timings))
        if not predictions:
            choice = ('original', 1)
        else:
            best = min(predictions.values())
            near_best = [c for c, t in predictions.items()
                         if t <= (1+_CORE_AUTO_TOLERANCE)*best]
            # A 2% tie goes to the original implementation, then fewer threads.
            choice = min(near_best, key=lambda c:(c[0] != 'original', c[1]))
        self.choices[choice] += 1
        return self._evaluate(choice[0], choice[1], coords, tuple(modes), first, last, full)


def _core_product_rows(U, coords, modes, ranks, first, last, full, matrices):
    """Keep the existing gather unchanged unless an adaptive policy is provided."""

    if len(modes) > 1 and isinstance(matrices, _CoreRowsAutoPolicy):
        return matrices.rows(coords, modes, first, last, full)
    return core_product_rows(U, coords, modes, ranks, first, last, full, matrices)


def core_unique_coordinates(coords, modes, dims):
    """
    Deduplicate compound coordinates, without integer overflow.
    """

    if not modes:
        return coords[:1], np.zeros(len(coords), dtype=np.intp)
    if multiply_dims([dims[j] for j in modes]) <= np.iinfo(np.int64).max:
        keys = coords[:, modes[0]].astype(np.int64, copy=True)
        for j in modes[1:]:
            keys *= int(dims[j])
            keys += coords[:, j].astype(np.int64, copy=False)
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    else:
        _, first, inverse = np.unique(coords[:, modes], axis=0, return_index=True, return_inverse=True)
    return coords[first], inverse.reshape(-1)


def core_contract(U, coords, vals, a, b, dims, ranks, alo, ahi, blo, bhi, pa, pb, matrices):
    """
    Contract a bounded set of entries using sparse accumulation or GEMM.
    """

    def rows(c, modes, lo, hi, full):
        return _core_product_rows(U, c, modes, ranks, lo, hi, full, matrices)

    def compressed(c, inverse, left, right, llo, lhi, rlo, rhi, lp, rp):
        D = np.zeros((len(c), rhi-rlo), dtype=np.float64)
        if len(right) == 1:
            j = right[0]
            core_scatter_factor(D, vals, inverse, U[j], coords[:, j], rlo)
        else:
            core_scatter_rows(D, vals, inverse, rows(coords, right, rlo, rhi, rp))
        return rows(c, left, llo, lhi, lp).T @ D

    if len(vals) >= 32:
        ca, ia = core_unique_coordinates(coords, a, dims)
        if len(ca) <= 0.7*len(vals):
            return compressed(ca, ia, a, b, alo, ahi, blo, bhi, pa, pb)
        del ca, ia
        cb, ib = core_unique_coordinates(coords, b, dims)
        if len(cb) <= 0.7*len(vals):
            return compressed(cb, ib, b, a, blo, bhi, alo, ahi, pb, pa).T
        del cb, ib
    A = rows(coords, a, alo, ahi, pa)
    B = rows(coords, b, blo, bhi, pb)
    B *= vals[:, None]
    return A.T @ B


def _core_early_contract(U, coords, vals, a, b, dims, ranks, alo, ahi, blo, bhi,
                         pa, pb, matrices, dense_budget, entry_window):
    """Group compound coordinates before imposing a bound on dense rows.
    Sparse adjacency is local to one input window, never full tensor size.
    """
    n = len(vals)
    wa, wb = ahi-alo, bhi-blo
    def local():
        if n <= entry_window:
            return core_contract(U,coords,vals,a,b,dims,ranks,alo,ahi,blo,bhi,pa,pb,matrices)
        C = np.zeros((wa,wb),dtype=np.float64)
        for lo in range(0,n,entry_window):
            hi = min(n,lo+entry_window)
            C += core_contract(U,coords[lo:hi],vals[lo:hi],a,b,dims,ranks,alo,ahi,blo,bhi,pa,pb,matrices)
        return C

    prefer_early = _core_prefer_early(coords,a,b,dims,wa,wb,entry_window)
    check_planes = False
    if not prefer_early:
        # A local contraction materializes and accumulates a dense plane for
        # every entry chunk. The sampled arithmetic model can miss this cost.
        # Reconsider only when either CSR orientation can reuse a full factor.
        chunks = (n+entry_window-1)//entry_window
        if (n >= 512 and chunks > 1 and len(a) == len(b) == 1
                and alo == blo == 0 and ahi == pa and bhi == pb
                and all(U[j].dtype == np.float64 and U[j].flags.c_contiguous for j in (a[0],b[0]))):
            # Approximate cost units: one plane accumulation reads two arrays
            # and writes one. Compare this traffic proxy with the existing
            # grouping-cost proxy; these are not calibrated execution times.
            plane_cost = 3*wa*wb
            sort_cost = _CORE_PLAN_SORT_COST*n*(1+len(dims)+np.log2(max(2,n)))
            check_planes = plane_cost*(chunks-1) > sort_cost
        if not check_planes:
            return local()
    ca, ia = core_unique_coordinates(coords, a, dims)
    cb, ib = core_unique_coordinates(coords, b, dims)
    # Estimate arithmetic, including gathering compound rows; compare both orientations.
    direct_cost = n*(wa*wb + wa*max(1,len(a)) + wb*max(1,len(b)))
    cost_a = n*wb + len(ca)*wa*(wb+max(1,len(a))) + len(cb)*wb*max(1,len(b))
    cost_b = n*wa + len(cb)*wb*(wa+max(1,len(b))) + len(ca)*wa*max(1,len(a))
    # Direct path is still bounded and avoids sorting the entries a second time.
    if n < 32 or min(cost_a,cost_b) >= 0.85*direct_cost:
        del ca, ia, cb, ib
        return local()
    flip = cost_b < cost_a
    if check_planes:
        # Use the exact occupancy and the existing memory-bounded slab size,
        # not the optimistic assumption that early needs just one GEMM.
        left, right, rows = (wb,wa,len(cb)) if flip else (wa,wb,len(ca))
        cap = max(1,max(1,dense_budget//4)//(8*(2*left+3*right)))
        slabs = (rows+cap-1)//cap
        if plane_cost*max(0,chunks-slabs) <= sort_cost:
            del ca, ia, cb, ib
            return local()
    if flip:
        ca, cb, ia, ib = cb, ca, ib, ia
        a,b,alo,ahi,blo,bhi,pa,pb,wa,wb = b,a,blo,bhi,alo,ahi,pb,pa,wb,wa
    # The outer routine reserves planes, batch accumulators and output tiles.
    # Use a conservative quarter of its dense budget for gathered rows and D.
    work = max(1,dense_budget//4)
    rows_cap = max(1,work//(8*(2*wa+3*wb)))
    # Additional dense gather is bounded independently of the row slab.
    entries_cap = max(1,min(n,work//(8*(3*wb+max(wa,wb)+4*len(dims)+16))))
    full_right = (len(b)==1 and blo==0 and bhi==pb and U[b[0]].dtype==np.float64
                  and U[b[0]].flags.c_contiguous)
    use_csr = n >= 512 and (full_right or (len(cb) <= 0.5*n and wb >= 128))
    if use_csr and full_right and len(ca)<=rows_cap:
        # CSR construction performs the row grouping itself; no argsort of ia.
        X=coo_matrix((np.asarray(vals,dtype=np.float64),(ia,coords[:,b[0]])),
                     shape=(len(ca),U[b[0]].shape[0])).tocsr()
        D=X @ U[b[0]]
        A=_core_product_rows(U,ca,a,ranks,alo,ahi,pa,matrices)
        C=A.T @ D
        return C.T if flip else C
    # Only the left rows need sorting; all entries of one row stay together.
    perm=np.argsort(ia,kind='stable')
    bounds=np.r_[0,np.cumsum(np.bincount(ia,minlength=len(ca)),dtype=np.int64)]
    C=np.zeros((wa,wb),dtype=np.float64)
    for lo in range(0,len(ca),rows_cap):
        hi = min(len(ca),lo+rows_cap)
        D = np.zeros((hi-lo,wb),dtype=np.float64)
        start,end = int(bounds[lo]),int(bounds[hi])
        # For a complete contiguous singleton factor, sparse matmul reuses U directly.
        # No dense gather proportional to the number of nonzeros is needed.
        chunk = end-start if use_csr and full_right else entries_cap
        for begin in range(start,end,max(1,chunk)):
            selected = perm[begin:min(end,begin+max(1,chunk))]
            inv = ia[selected]-lo
            v = np.asarray(vals[selected],dtype=np.float64)
            if use_csr and full_right:
                X = coo_matrix((v,(inv,coords[selected,b[0]])),shape=(hi-lo,U[b[0]].shape[0])).tocsr()
                D += X @ U[b[0]]
            elif use_csr:
                keys, local = np.unique(ib[selected],return_inverse=True)
                X = coo_matrix((v,(inv,local)),shape=(hi-lo,len(keys))).tocsr()
                B = _core_product_rows(U,cb[keys],b,ranks,blo,bhi,pb,matrices)
                D += X @ np.ascontiguousarray(B)
            elif len(b)==1:
                core_scatter_factor(D,v,inv,U[b[0]],coords[selected,b[0]],blo)
            else:
                B = _core_product_rows(U,coords[selected],b,ranks,blo,bhi,pb,matrices)
                core_scatter_rows(D,v,inv,B)
        A = _core_product_rows(U,ca[lo:hi],a,ranks,alo,ahi,pa,matrices)
        C += A.T @ D

    return C.T if flip else C


def _core_sample_rows(coords, cap):
    n=len(coords)
    if n<=cap:
        return coords
    
    # Three contiguous pieces retain local repetition; take a bounded sample.
    w=max(1,cap//3)
    return np.concatenate((coords[:w],coords[(n-w)//2:(n-w)//2+w],coords[-w:]),axis=0)


def _core_occupancy(coords, modes, dims, target):
    if not modes:
        return 1.
    
    n=len(coords)

    if n==0:
        return 0.
    if len(modes)==1:
        keys=coords[:,modes[0]]
        u=len(np.unique(keys)); half=len(np.unique(keys[:max(1,n//2)]))
    else:
        c,_=core_unique_coordinates(coords,modes,dims); u=len(c)
        c,_=core_unique_coordinates(coords[:max(1,n//2)],modes,dims); half=len(c)

    # Local scaling of occupancy, bounded by the actual dimensions and count.
    if target==n:
        return float(u)
    exponent=min(1.,max(0.,np.log2(max(1.,u/max(1,half)))))

    if target<n:
        # Avoid extrapolation to a smaller sample where exact occupancy is cheap.
        k=max(1,int(target))
        if len(modes)==1:return float(len(np.unique(coords[:k,modes[0]])))
        c,_=core_unique_coordinates(coords[:k],modes,dims);return float(len(c))
    
    return min(float(target),float(multiply_dims([dims[j] for j in modes])),max(float(u),u*(target/n)**exponent))


def _core_tiles(pa,pb,dense_budget,L,window):
    units=max(1,dense_budget//8)
    limit=max(1,units//16)

    if pa*pb<=limit: 
        wa,wb=pa,pb
    else:
        wb=min(pb,max(1,limit//min(pa,max(1,int(limit**.5)))))
        wa=min(pa,max(1,limit//wb))

    e=max(1,min(window,(units//4)//(4*(wa+wb)+4*L+16)))

    return wa,wb,e,((pa+wa-1)//wa)*((pb+wb-1)//wb)


def _core_local_cost(n,ua,ub,wa,wb,na,nb):
    # Mirrors the two scatter orientations available to core_contract, plus GEMM.
    cost=n*(wa*wb+wa*max(1,na)+wb*max(1,nb))

    if ua<=.7*n:
        cost=min(cost,ua*wa*(wb+max(1,na))+n*wb*max(1,nb))
    if ub<=.7*n:
        cost=min(cost,ub*wb*(wa+max(1,nb))+n*wa*max(1,na))

    return cost


def _core_early_cost(n,ua,ub,wa,wb,na,nb):
    return min(ua*wa*(wb+max(1,na))+n*wb*max(1,nb), ub*wb*(wa+max(1,nb))+n*wa*max(1,na))


def _core_prefer_early(coords,a,b,dims,wa,wb,entry_window,target=None):
    n=len(coords) if target is None else int(target)

    if n<=entry_window or n<32:
        return False
    
    # Cheap upper bound on the benefit: if even removing all but one GEMM cannot pay the grouping overhead, do not 
    # compute compound occupancies.
    chunks=(n+entry_window-1)//entry_window
    sort_cost=_CORE_PLAN_SORT_COST*n*(1+len(dims)+np.log2(max(2,n)))

    # Even the optimistic maximum saving in a dense contraction is bounded.
    if n*wa*wb + chunks*wa*wb < sort_cost:
        return False
    
    x=_core_sample_rows(coords,min(8192,entry_window))

    if len(x)<16:
        return False
    
    ua=_core_occupancy(x,a,dims,entry_window);ub=_core_occupancy(x,b,dims,entry_window)
    ga=_core_occupancy(x,a,dims,n);gb=_core_occupancy(x,b,dims,n)

    # Predict repeated dense row products, output writes and setup; grouping  must pay its additional 
    # sorting/index-building cost by a clear margin.
    before=chunks*(_core_local_cost(entry_window,ua,ub,wa,wb,len(a),len(b))+wa*wb+_CORE_PLAN_CALL_COST)
    after=_core_early_cost(n,ga,gb,wa,wb,len(a),len(b))+wa*wb+_CORE_PLAN_CALL_COST+sort_cost

    return min(ga,gb)<=.85*n and after*_CORE_PLAN_MARGIN < before


def _core_choose_free_mode(idxs, order, ranks, window, sorted_free=None, dims=None, dense_budget=None,
                     sorted_records=None, sorted_mode=None):
    if len(ranks)<2 or len(idxs)==0:
        return None,False
    
    n=len(idxs)
    L=len(ranks)
    width=min(n,window,16384)
    target=min(n,window)
    dims=list(dims)

    # Sample the stream that the actual contraction will consume. For retained records, reconstruct the logical 
    # coordinates exactly as the core does.
    pieces=[]
    with ExitStack() as stack:
        source=crt.fiber_source(sorted_records,stack) if sorted_records is not None else crt.sparse_norm_source(idxs,stack)
        for lo in sorted({0,(n-width)//2,n-width}):
            if sorted_records is not None:
                with crt.fiber_block(sorted_records,source,lo,lo+width) as rec:
                    other=[int(sorted_free)]+[j for j in range(L) if j not in (sorted_free,sorted_mode)]
                    x=np.empty((len(rec),L),dtype=rec.dtype['row']);x[:,sorted_mode]=rec['row'];x[:,other]=rec['key'];pieces.append(x)
            else:
                with crt.sparse_norm_block(idxs,source,lo,lo+width) as x:pieces.append(x[:,order].copy())

    # Evaluate direct contraction including the reuse already exploited by v41.
    a,b,pa,pb=core_partition(range(L),ranks)
    wa,wb,e,nt=_core_tiles(pa,pb,dense_budget,L,window)
    e=min(e,target)
    chunks=(target+e-1)//e
    direct=[]

    for x in pieces:
        ua=_core_occupancy(x,a,dims,e);ub=_core_occupancy(x,b,dims,e)
        direct.append(nt*chunks*(_core_local_cost(e,ua,ub,wa,wb,len(a),len(b))+wa*wb+_CORE_PLAN_CALL_COST))

    direct=float(np.mean(direct)); scores={None:direct}

    for j, rf in enumerate(ranks):
        if rf<=1:
            continue
        
        a,b,pa,pb=core_partition([k for k in range(L) if k!=j],ranks)
        wa,wb,e,nt=_core_tiles(pa,pb,dense_budget,L,window)
        vals=[]

        for x in pieces:
            groups=_core_occupancy(x,[j],dims,target)

            if groups<=0:
                continue
            
            # Each group costs setup, plane accumulation, and weighted update.
            # Treat within-group products conservatively as dense (no assumed reuse).
            per=max(1.,target/groups); calls=groups*max(1.,per/e)
            work=target*(wa*wb+wa*max(1,len(a))+wb*max(1,len(b)))
            work+=groups*wa*wb*rf + calls*(_CORE_PLAN_CALL_COST+wa*wb)
            work*=nt

            if j!=sorted_free:
                work+=_CORE_PLAN_SORT_COST*target*(1+L+np.log2(max(2,target)))
            vals.append(work)

        if vals:
            scores[j]=float(np.mean(vals))

    # Retain existing ordering when comparable, switching incurs another sort.
    best=min(scores,key=scores.get)
    if sorted_free in scores and scores[sorted_free]<=_CORE_PLAN_MARGIN*scores[best]:
        best=sorted_free
    if best is not None and scores[None]<=_CORE_PLAN_MARGIN*scores[best]:
        best=None

    wide=False
    if best is None:
        a,b,pa,pb=core_partition(range(L),ranks)
        wa,wb,e,nt=_core_tiles(pa,pb,dense_budget,L,window)
        wide=sum(_core_prefer_early(x,a,b,dims,wa,wb,e,target) for x in pieces) > len(pieces)//2
        
    return best,wide


def sparse_multilin_mult_out_of_core(UT, data, idxs, ordering, block_size=SPARSE_CORE_BLOCK_SIZE,
                                    sorted_records=None, sorted_mode=None, sorted_free=None, profile=False):
    """
    Compute the dense MLSVD core from sparse disk-backed arrays, for any tensor order.
    Balance the retained ranks into two compound modes and contract bounded entry blocks by matrix multiplication.
    Preserve all identity modes, or select a free mode using an estimated contraction cost. Group compound coordinates 
    before splitting the entries when the estimated savings justify the extra grouping. Retained sorted fibers can 
    supply the input directly from RAM or indexed compressed disk windows. Large compound ranks are tiled without 
    replicating the core. The factors and the dense core remain in RAM; only auxiliary arrays are bounded by the 
    workspace policy. For substantial compound Kronecker contractions, representative
    sparse blocks calibrate the original gather against a factorized gather with one,
    two or four workers. Singleton products and inexpensive contractions use the
    original gather without calibration. The selected kernel is entirely internal.

    Parameters
    ----------
    UT : list of float 2-D arrays
        Transposed factor matrices in logical mode order.

    data : float 1-D array or memmap
        Nonzero values of the sparse tensor.

    idxs : integer 2-D array or memmap
        Zero-based sparse coordinates in physical mode order.

    ordering : sequence of ints
        Maps logical modes to columns in idxs.

    block_size : int
        Maximum sparse input block size before workspace limits.

    sorted_records : structured array or None
        Optional sorted fiber records retained from the compression stage.

    sorted_mode, sorted_free : int or None
        Coordinate columns identifying the retained fiber ordering.

    profile : bool
        Print compression and calibration diagnostics when True.

    Returns
    -------
    S : float ndarray
        Dense MLSVD core with the retained multilinear ranks.
    """

    L = len(UT)
    dims = [u.shape[1] for u in UT]
    ranks = [u.shape[0] for u in UT]

    if L == 0 or block_size < 1:
        raise ValueError('Invalid tensor order or sparse contraction block size.')
    
    if len(data) == 0 or 0 in ranks:
        return np.zeros(ranks, dtype=np.float64)
    
    order = np.asarray(ordering, dtype=np.int64)
    if sorted_records is not None:
        if (sorted_free not in range(L) or sorted_mode not in range(L) or sorted_free == sorted_mode
                or len(sorted_records) != len(data) or sorted_records.dtype['key'].shape != (L-1,)):
            raise ValueError('Invalid sorted fiber records for the multilinear multiplication.')

    # Do not copy the complete factors: MLSVD already supplies float64 matrices.
    U = [np.asarray(u.T) for u in UT]
    core_bytes = 8*multiply_dims(ranks)
    budget, window, dense_budget = core_workspace(psutil.virtual_memory().available-core_bytes, data, idxs, L, block_size)
    
    if budget < 4096:
        raise MemoryError('Insufficient memory for the dense MLSVD core and sparse contraction workspace.')
    
    if sorted_records is not None:
        # Reserve the decoder and one frame before budgeting contraction windows.
        workspace = crt.fiber_reader_workspace(sorted_records)
        if workspace:
            budget, window, dense_budget = core_workspace(psutil.virtual_memory().available-core_bytes-workspace,
                                                          data, idxs, L, block_size)
            if budget < 4096:
                raise MemoryError('Insufficient memory for compressed sorted fibers and sparse contraction.')
        window = min(window, max(1, min(512*1024**2, budget//3)//(192+3*sorted_records.dtype.itemsize+24*L)))
    identities = [j for j in range(L) if ranks[j] == dims[j]
                  and np.count_nonzero(U[j]) == ranks[j] and np.all(U[j].diagonal() == 1)]
    if identities:
        free_modes = identities
        identity = grouped = True
        free = identities[0]
    else:
        free,wide = _core_choose_free_mode(idxs, order, ranks, window, sorted_free if sorted_records is not None else None,
                                dims, dense_budget, sorted_records, sorted_mode)
        grouped = free is not None
        free_modes = [free] if grouped else []
        identity = False

    a, b, pa, pb = core_partition([j for j in range(L) if j not in free_modes], ranks)
    rf = multiply_dims([ranks[j] for j in free_modes])

    # Verify whether the final core permutation requires an additional dense copy.
    axes = a+b+free_modes
    effective_axes = [j for j in axes if ranks[j] > 1]
    requires_copy = effective_axes != sorted(effective_axes) and effective_axes != sorted(effective_axes, reverse=True)

    if requires_copy and 2*core_bytes > 0.9*psutil.virtual_memory().available:
        raise MemoryError('Insufficient memory to allocate the dense MLSVD core and reorder its modes.')

    # Reserve room for the contraction matrix, group accumulator and batched update.
    # Rank tiles are chosen independently of the input size, then the entry window is bounded below.
    units = max(1, dense_budget//8)
    plane_limit = max(1, units//16)

    if pa*pb <= plane_limit:
        tile_a, tile_b = pa, pb
    else:
        tile_b = min(pb, max(1, plane_limit//min(pa, max(1, int(plane_limit**0.5)))))
        tile_a = min(pa, max(1, plane_limit//tile_b))

    tile_plane = tile_a*tile_b
    entry_window = max(1, min(window, (units//4)//(4*(tile_a+tile_b)+4*L+16)))

    if not grouped and not wide:
        window=min(window,entry_window)

    # Group the complete sparse input window before bounding dense rows.
    # A free rank can itself be large. Avoid allocating a batch of full free-mode rows in that case.
    # Free weights are gathered only for the current output tile.
    batch = min(256, max(1, (units//4)//tile_plane)) if grouped and not identity else 0
    if profile:
        method = 'grouped matrix contraction' if grouped else 'direct matrix contraction'
        if sorted_records is not None:
            method += ' (retained sorted fibers)'
        print(f'    [profile] Sparse core: {method} | {window:,} entries per input block | '
              f'compound ranks: {pa:,} x {pb:,} | rank tiles: {tile_a:,} x {tile_b:,} | '
              f'auxiliary memory budget: {budget/2**30:.3f} GiB')
        
    S = np.zeros((pa, pb, rf), dtype=np.float64)
    matrices = None
    ranks_array = np.asarray(ranks, dtype=np.int64)

    def process(coords, vals, presorted):
        if grouped:
            if len(free_modes)==1:
                keys=coords[:,free_modes[0]]
            else:
                keys=np.zeros(len(vals),dtype=np.int64)
                for j in free_modes:
                    keys *= ranks[j] if identity else dims[j]
                    keys += coords[:,j].astype(np.int64,copy=False)
            # Already ordered windows need no permutation, regardless of source.
            if not (presorted and free_modes == [sorted_free]) and np.any(keys[1:] < keys[:-1]):
                p = np.argsort(keys,kind='stable')
                coords, vals, keys = coords[p], vals[p], keys[p]
                del p
            bounds = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1])+1, len(keys)]
            
        for alo in range(0, pa, tile_a):
            ahi = min(pa, alo+tile_a)
            for blo in range(0, pb, tile_b):
                bhi = min(pb, blo+tile_b)

                if not grouped:
                    S[alo:ahi, blo:bhi, 0] += _core_early_contract(U, coords, vals, a, b, dims, ranks_array,
                        alo, ahi, blo, bhi, pa, pb, matrices, dense_budget, entry_window)
                    continue
                plane = (ahi-alo)*(bhi-blo)
                Bs = np.empty((min(batch, len(bounds)-1), plane)) if batch else None
                cs = np.empty(len(Bs), dtype=np.intp) if batch else None
                used = 0

                def flush():
                    nonlocal used
                    if not used:
                        return
                    # Bound the temporary output and the gathered free-mode weights, even if rf is large.
                    width = max(1, min(rf, (units//4)//(plane+used)))
                    for flo in range(0, rf, width):
                        fhi = min(rf, flo+width)
                        W = np.asarray(U[free][cs[:used], flo:fhi], dtype=np.float64)
                        update = Bs[:used].T @ W
                        S[alo:ahi, blo:bhi, flo:fhi] += update.reshape(ahi-alo, bhi-blo, fhi-flo)
                        del W, update
                    used = 0

                for lo, hi in zip(bounds[:-1], bounds[1:]):
                    c = int(keys[lo])
                    C = _core_early_contract(U, coords[lo:hi], vals[lo:hi], a, b, dims, ranks_array,
                        alo, ahi, blo, bhi, pa, pb, matrices, dense_budget, entry_window)
                    if identity:
                        S[alo:ahi, blo:bhi, c] += C
                    else:
                        Bs[used] = C.ravel()
                        cs[used] = c
                        used += 1
                        if used == len(Bs):
                            flush()
                    del C
                flush()

    with ExitStack() as stack:
        # The policy is local to this call; no monkey-patching or global thread
        # settings are required. Singleton contractions skip calibration entirely.
        # Tiny sparse inputs and narrow compound ranks complete faster without
        # a calibration pass; keep their established path unchanged.
        worth_calibrating = (len(data) >= 100_000 and
                             ((len(a) >= 2 and pa >= 4096) or
                              (len(b) >= 2 and pb >= 4096)))
        if worth_calibrating:
            limit = min(4, get_num_threads(), len(os.sched_getaffinity(0))
                        if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1))
            workers = 1
            while 2*workers <= limit:
                workers *= 2
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
            matrices = _CoreRowsAutoPolicy(pool, U, ranks, workers)
            calibration_start = time.perf_counter()
            matrices.calibrate(idxs, order, dims, a, b, pa, pb, tile_a, tile_b,
                               free_modes, window, entry_window, sorted_records,
                               sorted_mode, sorted_free)
            calibration_elapsed = time.perf_counter()-calibration_start
            if profile:
                print(f'    [profile] Sparse core adaptive calibration: '
                      f'{calibration_elapsed:.3f} seconds | '
                      f'{sum(len(x) for x in matrices.curves.values())} anchors | '
                      f'workers: {workers}')
        len_data = len(data)
        if sorted_records is not None:
            other = [int(sorted_free)] + [j for j in range(L) if j not in (sorted_free, sorted_mode)]
            source = crt.fiber_source(sorted_records, stack)
            for lo in range(0, len_data, window):
                hi = min(lo+window, len_data)
                with crt.fiber_block(sorted_records, source, lo, hi) as rec:
                    coords = np.empty((len(rec), L), dtype=rec.dtype['row'])
                    coords[:, sorted_mode] = rec['row']
                    coords[:, other] = rec['key']
                    process(coords, rec['value'], True)
                    del rec, coords
                if profile:
                    print(f'\r    [profile] Sparse core contraction: {100*hi/len_data:.1f}%', end='', flush=True)
        else:
            ds = crt.sparse_norm_source(data, stack)
            cs = crt.sparse_norm_source(idxs, stack)
            for lo in range(0, len_data, window):
                hi = min(lo+window, len_data)
                with crt.sparse_norm_block(data, ds, lo, hi) as vals, crt.sparse_norm_block(idxs, cs, lo, hi) as coords:
                    process(coords[:, order], vals, False)
                    del vals, coords
                if profile:
                    print(f'\r    [profile] Sparse core contraction: {100*hi/len_data:.1f}%', end='', flush=True)
        if profile:
            print(flush=True)
            if isinstance(matrices, _CoreRowsAutoPolicy):
                print(f'    [profile] Sparse core adaptive kernel choices: '
                      f'{dict(matrices.choices)}')

    S = S.reshape([ranks[j] for j in axes]).transpose(np.argsort(axes))

    if not (S.flags.c_contiguous or S.flags.f_contiguous):
        S = np.ascontiguousarray(S)

    return S


@lru_cache(maxsize=256)
def balanced_split(dims):
    """
    Find the contiguous partition of the tensor modes that minimizes the largest product of dimensions.

    Parameters
    ----------
    dims : tuple of ints
        Dimensions of the tensor in the order used for the contractions.

    Returns
    -------
    split : int
        Number of modes in the first group. Ties favor the middle of the sequence of modes.
    """

    L = len(dims)
    total = math.prod(dims)
    p = 1
    best = None
    split = L//2

    for k in range(1, L):
        p *= dims[k-1]
        key = (max(p, total//p), abs(k-L//2))
        if best is None or key < best:
            best = key
            split = k

    return split
