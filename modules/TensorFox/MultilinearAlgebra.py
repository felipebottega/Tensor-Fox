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
import sys
import time
import psutil
import numpy as np
from numpy import dot, zeros, empty, float64, array, sort, ceil, identity, argmax, inf, sqrt, arange
from numpy.linalg import norm, svd
import scipy as scp
import multiprocessing
import multiprocessing.pool
from functools import partial
from scipy.sparse import csr_matrix, coo_matrix
from numba import njit, prange, types, get_num_threads
from numba.typed import List
from contextlib import ExitStack

# Tensor Fox modules
import TensorFox.Auxiliar as aux
import TensorFox.Compression as cmpr
import TensorFox.Conversion as cnv
import TensorFox.Critical as crt


def multilin_mult_cpd(U, W, dims):
    """    
    Performs the multilinear multiplication (U[0],...,U[L-1])*(W[0], ..., W[L-1])*I = (U[0]*W[0],...,U[L-1]*W[L-1])*I, 
    where I.shape = dims = (W[0].shape[1],...,W[L-1].shape[1]) are the size of the columns of the W's.

    Inputs
    ------
    U: list of 2-D arrays
    W: list of 2-D arrays
    dims: list of ints

    Outputs
    -------
    S: float array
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

    Inputs
    ------
    UT: list of 2-D arrays
    T1: 2-D array
        First unfolding of T.
    dims: list of ints
        Dimension of T.

    Outputs
    -------
    S: float array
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

    Inputs
    ------
    U: list of 2-D arrays
    data: float 1-D arrays
        data[i] is the nonzero value of the tensor T at index idxs[i, :].
    idxs: int 2-D array
        Let nnz be the number of nonzero entries of the tensor T. Then idxs is an array of shape (nnz, L) such that
        idxs[i, :] is the index of the i-th nonzero entry.
    dims: list or tuple
        The dimensions (shape) of the tensor T.

    Outputs
    -------
    S: float array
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
    
    Inputs
    ------
    T: float array
    multi_rank: list of int
        The desired low multilinear rank.
        
    Outputs
    -------
    T_approx: float array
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
    S, U, UT, sigmas, _ = cmpr.mlsvd(T, Tsize, R_gen, options)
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
    (|T|^2 - |S|^2)/|T|^2 for orthonormal compression factors.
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

    Inputs
    ------
    factors: list of float 2-D ndarrays with shape (dims[i], R) each
        The CPD factors of some tensor.

    Outputs
    -------
    rank1_terms: list of float ndarrays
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

    Inputs
    ------
    X, Y, Z: 2-D float array
        The CPD factors of some third order tensor.
    m, n, p, R: int
    k: int
        Slice we want to compute.

    Outputs
    -------
    rank1_slices: 3-D float array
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
    without changing the tensor. While |cpd2tens(T) - cpd2tens(T_approx)| is the backward error of the CPD computation 
    problem, we have that min_s sqrt( |T_1 - T_approx_s(1)|^2 + ... + |T_R - T_approx_s(R)|^2 ) is the forward error of 
    the problem, where s is an element of the permutation group S_R.

    Inputs
    ------
    orig_factors: list of arrays
        The elements of the list are the factor matrices of the original tensor.
    approx_factors: list of arrays
        The elements of the list are the factor matrices of the approximated tensor.

    Outputs
    -------
    best_error: float
        Relative error of the best permutation found.
    best_factors: list
        List with the new factor matrices of the best permutation.
    best_s: list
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

    Inputs
    ------
    S: float array
        Tensor to be approximated.
    R: int
        CPD rank.

    Outputs
    -------
    lower_bound: float
        Lower bound for the relative CPD error.
    bounds: float 1-D array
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

    Inputs
    ----------
    Tsize : float
        Frobenius norm of the original tensor.
    sigmas : list
        Singular values computed for each mode during the MLSVD.
    R : int
        CPD rank.
    dims : tuple, list or array
        Dimensions of the original tensor.

    Outputs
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

    Inputs
    ------
    A: csr matrix
        Sparse matrix of shape (m, n).

    Outputs
    -------
    G: csr matrix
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

    Inputs
    ------
    core: float array
        Dense core updated in place.
    data: float 1-D array
        Values of one block of nonzeros.
    idxs: integer 2-D array
        Coordinates of the same block in the original mode order.
    U: list of float 2-D arrays
        Transposed compression matrices in logical mode order.
    ordering: integer 1-D array
        Index columns corresponding to the logical modes.
    first_offset: int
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
    """Accumulate disjoint output slabs without replicating the dense core."""
    for t in prange(workers):
        first = t*core.shape[0]//workers
        last = (t+1)*core.shape[0]//workers
        accumulate_sparse_core(core[first:last], data, idxs, U, ordering, first)


@njit(nogil=True, parallel=True)
def add_core_slice(core, B, weights, first, second):
    """Accumulate a weighted tile without allocating a broadcast copy of the core."""
    for i in prange(B.shape[0]):
        for j in range(B.shape[1]):
            v = B[i, j]
            for k in range(len(weights)):
                core[first+i, second+j, k] += v*weights[k]


def sparse_core_slice(temporary, Ua, Ub, Uc, identity, coords, values, selected, c, a, b, budget):
    """Contract one sparse slice with bounded dense row and rank tiles."""
    rows = coords[selected, a]
    cols = coords[selected, b]
    unique_rows, inverse = np.unique(rows, return_inverse=True)
    ra, rb = Ua.shape[1], Ub.shape[1]
    units = max(1, budget//8)
    # Use the full rank tile when possible. Otherwise split the output ranks
    # as well as active rows, rather than allocating an oversized dense product.
    tile_a = min(ra, max(1, units//4))
    tile_b = min(rb, max(1, units//(4*tile_a)))
    max_rows = max(1, units//(4*(tile_a+tile_b)))
    if len(unique_rows) > max_rows:
        row_order = np.argsort(inverse, kind='stable')
        ordered_inverse = inverse[row_order]
    else:
        row_order = None
    for begin in range(0, len(unique_rows), max_rows):
        end = min(begin+max_rows, len(unique_rows))
        nr = end-begin
        if row_order is None:
            rr, cc, vv = inverse, cols, values[selected]
        else:
            lo, hi = np.searchsorted(ordered_inverse, [begin, end])
            group = row_order[lo:hi]
            rr, cc, vv = inverse[group]-begin, cols[group], values[selected[group]]
        # The usual full-width product can reuse Ub directly. For rank tiling,
        # compact the slice columns to avoid copying all of Ub for each tile.
        if tile_b == rb and Ub.flags.c_contiguous:
            A = coo_matrix((vv, (rr, cc)), shape=(nr, Ub.shape[0])).tocsr()
            active_cols = None
            width_b = rb
        else:
            active_cols, ci = np.unique(cc, return_inverse=True)
            A = coo_matrix((vv, (rr, ci)), shape=(nr, len(active_cols))).tocsr()
            del ci
            # Reserve space for the gathered Ub tile as well as the products.
            width_b = min(tile_b, max(1, (units-nr*tile_a)//(len(active_cols)+nr+tile_a)))
        del rr, cc, vv
        for j in range(0, rb, width_b):
            je = min(rb, j+width_b)
            if active_cols is None:
                D = A @ Ub
            else:
                D = A @ np.ascontiguousarray(Ub[active_cols, j:je])
            for i in range(0, ra, tile_a):
                ie = min(ra, i+tile_a)
                B = Ua[unique_rows[begin:end], i:ie].T @ D
                if identity:
                    temporary[i:ie, j:je, c] += B
                elif B.size*len(Uc[c]) >= 100000:
                    add_core_slice(temporary, B, Uc[c], i, j)
                else:
                    # Only small tiles may use a broadcast temporary.
                    temporary[i:ie, j:je, :] += B[:, :, None]*Uc[c]
                del B
            del D
        del A


def sparse_core_grouped_3d(UT, data, idxs, ordering, block_size=2000000):
    """
    Compute the dense MLSVD core from bounded sparse slices and matrix products. Independent mappings are released after 
    each input block. The dense core is allocated once, and dense slice products are tiled by the available RAM.
    """
    logical_order = np.asarray(ordering, dtype=np.int64)
    dims = [u.shape[1] for u in UT]
    free = min(range(3), key=lambda a: (dims[a], UT[a].shape[0]))
    a, b = [j for j in range(3) if j != free]

    if UT[a].shape[0] > UT[b].shape[0]:
        a, b = b, a

    out_shape = tuple(u.shape[0] for u in UT)
    Ua, Ub, Uc = (np.asarray(UT[j].T, dtype=np.float64) for j in (a, b, free))

    if 0 in out_shape:
        return np.empty(out_shape, dtype=np.float64)
    
    identity = out_shape[free] == dims[free] and np.count_nonzero(Uc) == dims[free] and np.all(Uc.diagonal() == 1)

    # Reserve the actual core size before deriving the temporary workspace,
    # since np.zeros can commit physical memory lazily.
    core_bytes = 8*multiply_dims(out_shape)
    available = max(0, psutil.virtual_memory().available-core_bytes)
    budget = min(2*1024**3, int(available*0.1))

    if budget < 4096:
        raise MemoryError('Insufficient memory for the dense MLSVD core and sparse contraction workspace.')
    
    sparse_budget = min(512*1024**2, budget//3)
    dense_budget = budget-sparse_budget
    # Include input pages, stable sorting, gathers and sparse matrix construction.
    block_size = min(block_size, max(1, sparse_budget//(192+idxs.dtype.itemsize*3+data.dtype.itemsize)))
    temporary = np.zeros((out_shape[a], out_shape[b], out_shape[free]), dtype=np.float64)

    with ExitStack() as stack:
        data_source = crt.sparse_norm_source(data, stack)
        idxs_source = crt.sparse_norm_source(idxs, stack)

        for start in range(0, len(data), block_size):
            stop = min(start+block_size, len(data))
            with crt.sparse_norm_block(idxs, idxs_source, start, stop) as coords, \
                 crt.sparse_norm_block(data, data_source, start, stop) as raw_values:
                values = np.asarray(raw_values, dtype=np.float64)
                slices = coords[:, logical_order[free]]
                sort_idx = np.argsort(slices, kind='stable')
                ordered_slices = slices[sort_idx]
                cut = np.flatnonzero(np.diff(ordered_slices))+1
                bounds = np.r_[0, cut, len(sort_idx)]

                for i in range(len(bounds)-1):
                    selected = sort_idx[bounds[i]:bounds[i+1]]
                    c = int(ordered_slices[bounds[i]])
                    sparse_core_slice(temporary, Ua, Ub, Uc, identity, coords, values, selected, c,
                                      logical_order[a], logical_order[b], dense_budget)
                del values, raw_values, coords, slices, sort_idx, ordered_slices, cut, bounds, selected

    return np.transpose(temporary, axes=np.argsort([a, b, free]))


def sparse_multilin_mult_out_of_core(UT, data, idxs, ordering, block_size=1000000):
    """
    Compute the dense MLSVD core from disk-backed sparse COO arrays. Third-order tensors use grouped sparse slices and 
    bounded matrix products. Higher-order tensors use entry-wise accumulation with independent mappings. The input 
    compression factors are shared, including noncontiguous views.
    """

    if len(UT) == 3:
        return sparse_core_grouped_3d(UT, data, idxs, ordering)

    out_shape = tuple(u.shape[0] for u in UT)
    available = max(0, psutil.virtual_memory().available - 8*multiply_dims(out_shape))
    input_budget = min(64*1024**2, int(available*0.05))
    block_size = min(block_size, max(1, input_budget//(data.dtype.itemsize+idxs.dtype.itemsize*len(UT))))
    S = np.zeros(out_shape, dtype=np.float64)

    if S.size == 0:
        return S
    
    matrices = List.empty_list(types.Array(types.float64, 2, 'A'))
    for u in UT:
        matrices.append(np.asarray(u, dtype=np.float64))

    order = np.asarray(ordering, dtype=np.int64)
    workers = min(get_num_threads(), S.shape[0])

    # Threads share the input window and write separate slabs. Their only
    # replicated workspace contains the selected compression coefficients.
    if workers*8*sum(out_shape) > max(1024**2, input_budget//4):
        workers = 1

    with ExitStack() as stack:
        data_source = crt.sparse_norm_source(data, stack)
        idxs_source = crt.sparse_norm_source(idxs, stack)
        
        for start in range(0, len(data), block_size):
            stop = min(len(data), start+block_size)
            with crt.sparse_norm_block(data, data_source, start, stop) as values, \
                 crt.sparse_norm_block(idxs, idxs_source, start, stop) as coords:
                if workers > 1 and S.size*len(values) >= 10000000:
                    accumulate_sparse_core_parallel(S, values, coords, matrices, order, workers)
                else:
                    accumulate_sparse_core(S, values, coords, matrices, order)
                del values, coords
    return S
