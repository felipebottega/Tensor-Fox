"""
Compression Module
==================
This module is responsible for all routines related to the compression of tensors, which amounts to computing its
MLSVD and truncating it.

References
==========

- L. De Lathauwer, B. De Moor, and J. Vandewalle, A Multilinear Singular Value Decomposition, SIAM J. Matrix Anal.
  Appl., 21 (2000), pp. 1253-1278.

- N. Vannieuwenhoven, R. Vandebril, and K. Meerbergen, A new truncation strategy for the higher-order singular value
  decomposition, SIAM J. Sci. Comput. 34 (2012), no. 2, A1027-A1052.
   
- https://en.wikipedia.org/wiki/Higher-order_singular_value_decomposition#Computation

- N. Halko, P. Martinsson, and J. Tropp. Finding structure with randomness: probabilistic algorithms for constructing
  approximate matrix decompositions (2009).

- S. Voronin and P.Martinsson. RSVDPACK: Subroutines for computing partial singular value decompositions via
  randomized sampling on single core, multi core, and GPU architectures (2015).
"""

# Python modules
import sys
import shutil
import tempfile
import time
from contextlib import nullcontext, ExitStack
import numba
import numpy as np
from numpy import identity, ones, empty, array, asarray, uint64, float32, float64, copy, sqrt, dot, argmax, newaxis, sign, log10
from numpy.linalg import norm
from scipy.linalg import qr, lu, svd, get_lapack_funcs
import psutil
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# Tensor Fox modules
import TensorFox.Critical as crt
import TensorFox.Auxiliar as aux
import TensorFox.Conversion as cnv
import TensorFox.MultilinearAlgebra as mlinalg


def mlsvd(T, R, options=None, Tsize=None):
    """
    This function computes a truncated MLSVD of tensors of any order. The output is such that T = (U_1,...,U_L)*S, and
    the core tensor, compression matrices and singular values follow the original mode ordering.
    The first unfolding is not retained after compression.
    The parameter n_iter of the randomized SVD is set to 2. It is only good to increase this value when the tensor has
    much noise. Still this issue is addressed by the low rank CPD approximation, so n_iter=2 is enough.

    Parameters
    ----------
    T : float array or list
        Tensor in coordinates, or sparse tensor T = [data, idxs, dims]. 
        For out-of-core MLSVD, data and idxs must be NumPy .npy arrays opened with np.load(path, mmap_mode='r'). The 
        array data has shape (nnz,) and floating-point values, idxs has shape (nnz, L) and contains zero-based integer 
        indices, one unique coordinate row per nonzero tensor entry. dims is a small sequence of L positive integers. 
        data[i] is the value at coordinate idxs[i, :]. Both disk-backed arrays may have arbitrary entry order. Temporary 
        disk files are used to group fibers, while the factor matrices and dense compressed core remain in RAM.

    R : int
        An upper bound for the multilinear rank of T. Normally one will use the rank of T.

    options : class
        Class with the parameters previously defined. If None, the default options from make_options() are used.

    Tsize : float
        Frobenius norm of T.

    Returns
    -------
    S : float array
        Core tensor of the MLSVD.

    U : list of float 2-D arrays or None
        List with truncated matrices of the original U, or None when compression is disabled.

    sigmas : list of float 1-D arrays or None
        List with truncated arrays of the original sigmas, or None when compression is disabled. Modes skipped by
        mlsvd_shortcut contain NaNs, since their singular values are not computed.

    rel_error : float or None
        Only available if display > 2 or display < -1. Equal to zero when compression is disabled.
    """   

    # INITIALIZE RELEVANT VARIABLES.

    sigmas = []
    U = []
    out_of_core = False

    # Set options.
    options = aux.make_options(options)
    profile = options.profile
    trunc_dims = options.trunc_dims
    display = options.display
    mlsvd_method = options.mlsvd_method
    tol_mlsvd = options.tol_mlsvd
    svd_n_components = options.svd_n_components
    num_threads = options.num_threads
    
    # Verify if T is sparse, in which case it will be given as a list with the data.
    if type(T) == list:
        data, idxs, dims = T
        out_of_core = isinstance(data, np.memmap) or isinstance(idxs, np.memmap)
        if not out_of_core:
            data = asarray(data, dtype=float64)
            idxs = asarray(idxs, dtype=uint64)
        dims = array(dims)
        numba.set_num_threads(max(1, int(numba.config.NUMBA_NUM_THREADS - 2)) if num_threads is None else num_threads)
    else:
        dims = T.shape
        numba.set_num_threads(numba.config.NUMBA_NUM_THREADS if num_threads is None else num_threads)

    # Compute the norm of T.
    if Tsize is None:
        if type(T) == list and (isinstance(data, np.memmap) or isinstance(idxs, np.memmap)):
            Tsize = aux.sparse_norm_out_of_core(data, idxs, dims)
        else:
            Tsize = norm(T[0]) if type(T) == list else norm(T)

    if display != 0 and display != 5:
        print(f'    |T| = {Tsize}')

    L = len(dims) 

    if type(tol_mlsvd) == list:
        if L > 3:
            tol_mlsvd = tol_mlsvd[0]
        else:
            tol_mlsvd = tol_mlsvd[1]

    # Compression is mandatory for sparse tensors.
    if type(T) == list and tol_mlsvd == -1:
        print('Executing sparse MLSVD with tol_mlsvd = 1e-16.')
        tol_mlsvd = 1e-16
        options.tol_mlsvd = tol_mlsvd

    # MLSVD sparse method must be used only for the correct format.
    if mlsvd_method == 'sparse' and type(T) != list:
        sys.exit('MLSVD sparse method must be used only for the correct format.')

    # tol_mlsvd = -1 means no truncation and no compression, that is, the original tensor.
    if tol_mlsvd == -1:
        return T, None, None, 0.0

    # Reorder in-memory tensors only. Keep the original sparse coordinates for a possible fallback.
    T_orig = [data, idxs, dims] if type(T) == list else T
    trunc_dims_orig = trunc_dims
    ordering = np.arange(L)
    if not out_of_core:
        T, ordering = aux.sort_dims(T_orig)
        if type(T) == list:
            data, idxs, dims = T
        else:
            dims = T.shape
        if type(trunc_dims) == list:
            trunc_dims = [trunc_dims[l] for l in ordering]
            options.trunc_dims = trunc_dims

    # Verify if the rank heuristic fits within the available RAM budget.
    if svd_n_components is None:
        fallback_ranks, required_memory_gib = memory_rank_heuristic(dims, R)
    else:
        fallback_ranks = []

    # T is sparse, with memory-mapped nonzeros and indices.
    if type(T) == list and out_of_core:
        S, U, sigmas = mlsvd_out_of_core(data, idxs, dims, R, options, fallback_ranks)

    # T is sparse.
    elif type(T) == list:
        try:
            for l in range(L):
                if display != 0 and display != 5:
                    print('    Compressing unfolding mode', ordering[l]+1)
                if profile:
                    start = time.time()
                Tl = cnv.sparse_unfold(data, idxs, dims, l+1)
                if profile:
                    end = time.time()
                    print(f"    [profile] MLSVD unfolding mode {ordering[l]+1} (shape {Tl.shape}): {round(end - start, 7)} seconds | RAM: {aux.memory_usage():.3f} GiB")
                if profile:
                    start = time.time()
                mlsvd_method = 'sparse'
                U, sigmas, Vlt, dim = compute_svd(Tl, U, sigmas, dims, R, mlsvd_method, tol_mlsvd, L, l, svd_n_components, fallback_ranks)
                if profile:
                    end = time.time()
                    print(f"    [profile] MLSVD SVD mode {ordering[l]+1}: {round(end - start, 7)} seconds | RAM: {aux.memory_usage():.3f} GiB")

            del Tl, Vlt

            # Compute (U_1^T,...,U_L^T)*T = S.
            UT = [U[l].T for l in range(L)]
            if display != 0 and display != 5:
                print('    Computing sparse multilinear multiplication')
            if profile:
                start = time.time()
            S = mlinalg.sparse_multilin_mult(UT, data, idxs, dims, profile=profile)
            if profile:
                end = time.time()
                print(f"    [profile] MLSVD sparse multilinear multiplication: {round(end - start, 7)} seconds | RAM: {aux.memory_usage():.3f} GiB")
            
            success = True
        except (ValueError, OverflowError, MemoryError):
            # The sparse unfolding failed. Restart the MLSVD without explicit unfoldings.
            if display != 0:
                print('    Switching to the out-of-core MLSVD algorithm while keeping the tensor in RAM.')
            success = False

        # Retry the MLSVD using implicit Gram matrices.
        if not success:
            Tl = None
            Vlt = None
            UT = None
            U = []
            sigmas = []

            # Restart in the original mode order, without retaining the reordered coordinates.
            T = T_orig
            data, idxs, dims = T
            if len(fallback_ranks) != 0:
                fallback_ranks = aux.unsort_dims(fallback_ranks, ordering)
            ordering = np.arange(L)
            trunc_dims = trunc_dims_orig
            options.trunc_dims = trunc_dims

            try:
                S, U, sigmas = mlsvd_out_of_core(data, idxs, dims, R, options, fallback_ranks)
            except Exception as e:
                sys.exit(f"The in-memory MLSVD failed. Consider using the out-of-core approach. Error: {e}")

    # Compute MLSVD base on sequentially truncated method.
    elif mlsvd_method == 'seq':
        S_dims = copy(dims)
        S = T
        for l in range(L):
            if display != 0 and display != 5:
                print('    Compressing unfolding mode', ordering[l]+1)
            if profile:
                start = time.time()
            Sl = cnv.unfold(S, l+1)
            U, sigmas, Vlt, dim = compute_svd(Sl, U, sigmas, dims, R, mlsvd_method, tol_mlsvd, L, l, svd_n_components, fallback_ranks)

            # Compute l-th unfolding of S truncated at the l-th mode.
            Sl = (Vlt.T * sigmas[-1]).T
            S_dims[l] = dim
            S = cnv.foldback(Sl, S_dims, l+1)
            if profile:
                end = time.time()
                print(f"    [profile] MLSVD sequential compression mode {ordering[l]+1}: {round(end - start, 7)} seconds | RAM: {aux.memory_usage():.3f} GiB")

        del Sl, Vlt

    # Compute MLSVD based on classic method.
    elif mlsvd_method == 'classic':
        for l in range(L):
            if display != 0 and display != 5:
                print('    Compressing unfolding mode', ordering[l]+1)
            if profile:
                start = time.time()
            Tl = cnv.unfold(T, l+1)
            if l == 0:
                first_unfolding = Tl
            U, sigmas, Vlt, dim = compute_svd(Tl, U, sigmas, dims, R, mlsvd_method, tol_mlsvd, L, l, svd_n_components, fallback_ranks)
            if profile:
                end = time.time()
                print(f"    [profile] MLSVD compression mode {ordering[l]+1}: {round(end - start, 7)} seconds | RAM: {aux.memory_usage():.3f} GiB")

        # Compute (U_1^T,...,U_L^T)*T = S.
        UT = [U[l].T for l in range(L)]
        if profile:
            start = time.time()
        del Tl, Vlt
        S = mlinalg.multilin_mult(UT, first_unfolding, dims)
        del first_unfolding
        if profile:
            end = time.time()
            print(f"    [profile] MLSVD multilinear multiplication: {round(end - start, 7)} seconds | RAM: {aux.memory_usage():.3f} GiB")

    # Specific truncation is given by the user.
    if type(trunc_dims) == list and not (type(T) == list and out_of_core):
        slices = []
        for l in range(L):
            slices.append(slice(0, trunc_dims[l]))
            U[l] = U[l][:, :min(trunc_dims[l], U[l].shape[1])]    # trunc_dims[l] can't be higher than U[l].shape[1]
        S = S[tuple(slices)]

    # Compute error of compressed tensor.
    best_error = None
    if display > 2 or display < -1:
        # Sparse tensor.
        if profile:
            start = time.time()
        if type(T) == list:
            best_error = mlinalg.compute_error(T, Tsize, S, U, dims)
        # Dense tensor.
        else:
            best_error = mlinalg.compute_error(T, Tsize, S, U, S.shape)
    # Estimate minimum error for the rank-R CPD based on the singular values computed.
    if display != 0 and display != 5 and type(R) == int and R > 0:
        estimated_error = mlinalg.estimate_cpd_error(Tsize, sigmas, R, dims)
        if not np.isnan(estimated_error):
            print(f"    Estimated minimum relative error for rank-{R} CPD = {estimated_error:.6e}")

    # Restore the original mode order before returning the decomposition.
    if not np.array_equal(ordering, np.arange(L)):
        S = S.transpose(np.argsort(ordering))
        U = aux.unsort_dims(U, ordering)
        sigmas = aux.unsort_dims(sigmas, ordering)
    if not (S.flags.c_contiguous or S.flags.f_contiguous):
        S = np.ascontiguousarray(S)

    return S, U, sigmas, best_error


def compute_svd(Tl, U, sigmas, dims, R, mlsvd_method, tol_mlsvd, L, l, svd_n_components, fallback_ranks):
    """
    Subroutine of mlsvd that computes a truncated randomized SVD of a tensor unfolding.
    For sparse tensors, the SVD is computed through the Gram matrix. The number of singular components is determined by
    the rank heuristic, the memory-based fallback ranks, or svd_n_components when explicitly specified by the user.
    The resulting decomposition is further truncated by clean_compression.

    Parameters
    ----------
    Tl : float 2-D array or sparse matrix
        Tensor unfolding to be decomposed.

    U : list of float 2-D arrays
        Previously computed compression matrices.

    sigmas : list of float 1-D arrays
        Previously computed singular values.

    dims : sequence of ints
        Dimensions of the original tensor.

    R : int
        Reference rank used to determine the number of singular components.

    mlsvd_method : str
        MLSVD method determining how the SVD is computed.

    tol_mlsvd : float
        Tolerance used to truncate the singular components.

    L : int
        Order of the original tensor.

    l : int
        Zero-based index of the current mode.

    svd_n_components : int or None
        Explicit number of singular components. Overrides the rank heuristic.

    fallback_ranks : list
         Compression ranks to use when the original MLSVD rank heuristic exceeds the available memory budget. An empty 
         list means that the original heuristic is used. Ignored when svd_n_components is explicitly specified by the 
         user.

    Returns
    -------
    U : list of float 2-D arrays
        Compression matrices, including the newly computed factor.

    sigmas : list of float 1-D arrays
        Singular values, including those of the current mode.

    Vlt : float 2-D array
        Truncated right singular vectors of the decomposed matrix.

    dim : int
        Number of singular components retained after truncation.
    """
    
    low_rank = min(R, dims[l])

    if svd_n_components is None:
        if len(fallback_ranks) == 0:
            n_components = min(dims[l], max(1, int(max(L, log10(dims[l]*dims[l]*L)) * low_rank / 2)))
        else:
            n_components = fallback_ranks[l]
    else:
        n_components = svd_n_components

    if mlsvd_method == 'sparse':
        Tl = mlinalg.sparse_dot(Tl)

        # Convert sufficiently dense Gram matrices to dense arrays to speed up the randomized SVD, provided enough 
        # available memory remains for a safe conversion.
        size = Tl.shape[0] * Tl.shape[1]
        density = Tl.nnz / size
        dense_bytes = size * Tl.dtype.itemsize
        if density >= 0.2 and dense_bytes <= 0.4 * psutil.virtual_memory().available:
            Tl = Tl.toarray(order='C')

        Ul, sigma_l, Vlt = randomized_svd(Tl, n_components, n_oversamples=10, n_iter=2)
        sigma_l = sqrt(sigma_l)
    else:
        Ul, sigma_l, Vlt = randomized_svd(Tl, n_components, n_oversamples=10, n_iter=2)

    # Truncate more based on energy.
    Ul, sigma_l, Vlt, dim = clean_compression(Ul, sigma_l, Vlt, tol_mlsvd, L)
    sigmas.append(sigma_l)
    U.append(Ul)

    return U, sigmas, Vlt, dim


def clean_compression(U, sigma, Vt, tol_mlsvd, L):
    """
    This function truncates the MLSVD in two stages.

    First, an energy-based truncation is performed by requiring that the relative discarded spectral energy in each mode
    be smaller than tol_mlsvd / L.

    Second, singular values that are simultaneously smaller than 10 x 1.49e-8 times the largest singular value and 
    smaller than 1e-5 in absolute magnitude are discarded. These values are considered strong candidates for numerical 
    zeros, particularly when the singular values are obtained from the decomposition of a Gram matrix.

    The second criterion is intended to prevent numerical noise from artificially increasing the dimensions of the 
    compressed tensor. However, it does not guarantee that the discarded singular values are exactly zero, and their
    removal may introduce an additional compression error beyond the tolerance established by the first criterion.
    
    Parameters
    ----------
    U, sigma, Vt : float arrays
        Arrays of some SVD of the form M = U * diag(sigma) * V^T.

    tol_mlsvd : float
        Tolerance criterion for the truncation. The idea is to obtain a truncation (U_1,...,U_L)*S such that
        ‖T - (U_1,...,U_L)*S‖ / ‖T‖ < tol_mlsvd.

    L : int
        Number of modes of the original tensor.

    Returns
    -------
    U, sigma, Vt : float ndarrays
        Arrays of the SVD after truncation.

    dim : int
        New dimension size after truncation. 
    """    

    # INITIALIZE RELEVANT VARIABLES.
    eps = tol_mlsvd/L
    sigma_squared_sum = np.sum(sigma**2)

    # COMPUTE TRUNCATION.
    sigma_len = len(sigma)
    for i in range(1, sigma_len):
        Tl_trunc_error = np.sum(sigma[i:]**2)/sigma_squared_sum
        if Tl_trunc_error < eps:
            sigma = sigma[:i]
            U = U[:, :i]
            Vt = Vt[:i, :]
            break
    
    # CLEAN SMALLEST SINGULAR VALUES CANDIDATES FOR BEING ZERO.
    if tol_mlsvd > 0:
        sigma_len = len(sigma)
        delta1 = 10 * (1.49 * 10**(-8))    # 10 * sqrt(eps_machine)
        delta2 = 10**(-5)
        for i in range(1, sigma_len):
            if sigma[i] < delta1 * sigma[0] and sigma[i] < delta2:
                sigma = sigma[:i]
                U = U[:, :i]
                Vt = Vt[:i, :]
                break    
            
    # Size of truncation.
    dim = sigma.size

    return U, sigma, Vt, dim
    
    
def safe_sparse_dot(a, b):
    """
    Dot product that handle the sparse matrix case correctly.

    Parameters
    ----------
    a : array or sparse matrix

    b : array or sparse matrix
    
    Returns
    -------
    dot_product : array or sparse matrix
        sparse if a and b are sparse.
    """

    return a @ b


def qr_basis(Y, block_size=None):
    """
    Computes the orthonormal factor of the economic QR decomposition without explicitly constructing R.
    """

    if block_size is None:
        if not np.isfinite(Y).all():
            raise ValueError('Nonfinite matrix in QR decomposition.')
        Y = np.asfortranarray(Y)
    else:
        Y = np.asfortranarray(Y)
        flat = Y.ravel(order='F')
        for start in range(0, flat.size, block_size):
            if not np.isfinite(flat[start:start+block_size]).all():
                raise ValueError('Nonfinite matrix in QR decomposition.')
        del flat

    geqrf, orgqr = get_lapack_funcs(('geqrf', 'orgqr'), (Y,))

    _, _, work, info = geqrf(Y, lwork=-1, overwrite_a=True)

    if info != 0:
        raise ValueError('GEQRF workspace query failed.')

    Y, tau, work, info = geqrf(Y, lwork=int(work[0]), overwrite_a=True)

    if info != 0:
        raise ValueError('GEQRF failed.')

    Y = Y[:, :min(Y.shape)]

    _, work, info = orgqr(Y, tau, lwork=-1, overwrite_a=True)

    if info != 0:
        raise ValueError('ORGQR workspace query failed.')

    Y, work, info = orgqr(Y, tau, lwork=int(work[0]), overwrite_a=True)

    if info != 0:
        raise ValueError('ORGQR failed.')

    return Y

    
def randomized_range_finder(A, size, n_iter, random_state=None):

    random_state = np.random.mtrand._rand

    Q = random_state.normal(size=(A.shape[1], size))

    if A.dtype.kind == 'f':
        Q = Q.astype(A.dtype, copy=False)

    for i in range(n_iter):
        Y = safe_sparse_dot(A, Q)
        del Q
        Q, U_lu = lu(Y, permute_l=True, overwrite_a=True)
        del Y, U_lu

        Y = safe_sparse_dot(A.T, Q)
        del Q
        Q, U_lu = lu(Y, permute_l=True, overwrite_a=True)
        del Y, U_lu

    Y = safe_sparse_dot(A, Q)
    del Q

    Q = qr_basis(Y)
    del Y

    return Q


def randomized_svd(M, n_components, n_oversamples=10, n_iter='auto', transpose='auto', flip_sign=True, random_state=0):
    """
    Computes a truncated randomized SVD

    Parameters
    ----------
    M : ndarray or sparse matrix
        Matrix to decompose

    n_components : int
        Number of singular values and vectors to extract.

    n_oversamples : int (default is 10)
        Additional number of random vectors to sample the range of M so as
        to ensure proper conditioning. The total number of random vectors
        used to find the range of M is n_components + n_oversamples. Smaller
        number can improve speed but can negatively impact the quality of
        approximation of singular vectors and singular values.

    n_iter : int or 'auto' (default is 'auto')
        Number of power iterations. It can be used to deal with very noisy
        problems. When 'auto', it is set to 4, unless `n_components` is small
        (< .1 * min(X.shape)) `n_iter` in which case is set to 7.
        This improves precision with few components.

        .. versionchanged:: 0.18

    power_iteration_normalizer : 'auto' (default), 'QR', 'none'
        Whether the power iterations are normalized with step-by-step
        QR factorization (the slowest but most accurate), 'none'
        (the fastest but numerically unstable when `n_iter` is large, e.g.
        typically 5 or larger). The 'auto' mode applies no normalization 
        if `n_iter` <= 2.

        .. versionadded:: 0.18

    transpose : True, False or 'auto' (default)
        Whether the algorithm should be applied to M.T instead of M. The
        result should approximately be the same. The 'auto' mode will
        trigger the transposition if M.shape[1] > M.shape[0] since this
        implementation of randomized SVD tend to be a little faster in that
        case.

        .. versionchanged:: 0.18

    flip_sign : boolean, (True by default)
        The output of a singular value decomposition is only unique up to a
        permutation of the signs of the singular vectors. If `flip_sign` is
        set to `True`, the sign ambiguity is resolved by making the largest
        loadings for each component in the left singular vectors positive.

    random_state : int, RandomState instance or None, optional (default=None)
        The seed of the pseudo random number generator to use when shuffling
        the data, i.e. getting the random vectors to initialize the algorithm.
        Pass an int for reproducible results across multiple function calls.
        See the random_state glossary entry.

    Notes
    -----
    This algorithm finds a (usually very good) approximate truncated
    singular value decomposition using randomization to speed up the
    computations. It is particularly fast on large matrices on which
    you wish to extract only a small number of components. In order to
    obtain further speed up, `n_iter` can be set <=2 (at the cost of
    loss of precision).

    References
    ----------
    * Finding structure with randomness: Stochastic algorithms for constructing
      approximate matrix decompositions
      Halko, et al., 2009 https://arxiv.org/abs/0909.4061

    * A randomized algorithm for the decomposition of matrices
      Per-Gunnar Martinsson, Vladimir Rokhlin and Mark Tygert

    * An implementation of a randomized algorithm for principal component
      analysis
      A. Szlam et al. 2014
    """
    
    random_state = np.random.mtrand._rand
    n_random = n_components + n_oversamples
    n_samples, n_features = M.shape

    if n_iter == 'auto':
        # Checks if the number of iterations is explicitly specified
        # Adjust n_iter. 7 was found a good compromise for PCA. 
        n_iter = 7 if n_components < .1 * min(M.shape) else 4

    if transpose == 'auto':
        transpose = n_samples < n_features
    if transpose:
        # this implementation is a bit faster with smaller shape[1]
        M = M.T
    
    Q = randomized_range_finder(M, size=n_random, n_iter=n_iter, random_state=random_state)

    # project M to the (k + p) dimensional space using the basis vectors
    B = safe_sparse_dot(Q.T, M)
    
    # compute the SVD on the thin matrix: (k + p) wide
    Uhat, s, V = svd(B, full_matrices=False)
    
    del B
    U = dot(Q, Uhat)

    if flip_sign:
        if not transpose:
            U, V = svd_flip(U, V)
        else:
            # In case of transpose u_based_decision=false
            # to actually flip based on u and not v.
            U, V = svd_flip(U, V, u_based_decision=False)

    if transpose:
        # transpose back the results according to the input convention
        return V[:n_components, :].T, s[:n_components], U[:, :n_components].T
    else:
        return U[:, :n_components], s[:n_components], V[:n_components, :]


def svd_flip(u, v, u_based_decision=True):
    """
    Sign correction to ensure deterministic output from SVD.

    Adjusts the columns of u and the rows of v such that the loadings in the
    columns in u that are largest in absolute value are always positive.

    Parameters
    ----------
    u : ndarray
        u and v are the output of `linalg.svd` or
        :func:`~sklearn.utils.extmath.randomized_svd`, with matching inner
        dimensions so one can compute `np.dot(u * s, v)`.

    v : ndarray
        u and v are the output of `linalg.svd` or
        :func:`~sklearn.utils.extmath.randomized_svd`, with matching inner
        dimensions so one can compute `np.dot(u * s, v)`.

    u_based_decision : boolean, (default=True)
        If True, use the columns of u as the basis for sign flipping.
        Otherwise, use the rows of v. The choice of which variable to base the
        decision on is generally algorithm dependent.


    Returns
    -------
    u_adjusted, v_adjusted : arrays with the same dimensions as the input.

    """
    
    if u_based_decision:
        # columns of u, rows of v
        max_abs_cols = argmax(np.abs(u), axis=0)
        signs = sign(u[max_abs_cols, range(u.shape[1])])
        u *= signs
        v *= signs[:, newaxis]
    else:
        # rows of v, columns of u
        max_abs_rows = argmax(np.abs(v), axis=1)
        signs = sign(v[range(v.shape[0]), max_abs_rows])
        u *= signs
        v *= signs[:, newaxis]
    return u, v


def test_truncation(T, trunc_list, display=True, n_iter=2):
    """
    This function test one or several possible truncations for the MLSVD of T, showing the error of each one. It is
    possible to accomplish the same results calling the function mlsvd with display=3 but this is not advisable since
    each call recomputes the same unfolding SVD's.
    The variable trunc_list must be a list of truncations. Even if it is only one truncation, it must be a list with one
    truncation only.
    """

    # Set the main variables about T.
    dims = T.shape
    L = len(dims)
    Tsize = norm(T)

    # Transform list into array and get the maximum for each dimension.
    max_trunc_dims = np.max(array(trunc_list), axis=0)

    # Compute truncated SVD of all unfoldings of T.
    sigmas = []
    U = []
    T1 = empty((dims[0], mlinalg.multiply_dims(dims) // dims[0]), dtype=float64)
    for l in range(L):
        Tl = cnv.unfold(T, l+1)
        if l == 0:
            T1 = cnv.unfold_C(T, l+1)
        low_rank = min(dims[l], max_trunc_dims[l])
        Ul, sigma_l, Vlt = randomized_svd(Tl, low_rank, n_iter=n_iter)
        sigmas.append(sigma_l)
        U.append(Ul)

    # Save errors in a list.
    trunc_error = []

    # Truncated MLSVD.
    for trunc in trunc_list:
        # S, U and UT truncated.
        current_dims = trunc
        current_U = []
        current_sigmas = []
        for l in range(L):
            current_U.append(U[l][:, :current_dims[l]])
            current_sigmas.append(sigmas[l][:current_dims[l]])
        current_UT = [current_U[l].T for l in range(L)]
        S = mlinalg.multilin_mult(current_UT, T1, dims)

        # Error of truncation.
        current_error = mlinalg.compute_error(T, Tsize, S, current_U, current_dims)
        trunc_error.append(current_error)

        # Display results.
        if display:
            print('Truncation:', current_dims)
            print('Error:', current_error)
            print()

    return trunc_error
    

def gram_lu_basis(Y):
    """Compute P @ L from LU in the existing Fortran-ordered workspace, without forming U or P."""
    flat = Y.ravel(order='F')
    for start in range(0, flat.size, 1000000):
        if not np.isfinite(flat[start:start+1000000]).all():
            raise ValueError('Nonfinite matrix in LU decomposition.')
    del flat
    getrf, = get_lapack_funcs(('getrf',), (Y,))
    Y, piv, info = getrf(Y, overwrite_a=True)
    if info < 0:
        raise ValueError('GETRF failed in the implicit Gram range finder.')
    # Positive info means a singular triangular factor, which is admissible
    # here: the range finder only uses the permuted lower factor.
    for j in range(Y.shape[1]):
        Y[:j, j] = 0.0
        Y[j, j] = 1.0
    for j in range(len(piv)-1, -1, -1):
        r = piv[j]
        if r != j:
            Y[[j, r], :] = Y[[r, j], :]
    return Y


def _gram_power_iterations(nnz, nrows, width):
    # Use Python integers to avoid overflow for large sparse tensors.
    cost = int(nnz)*int(width) + int(nrows)*int(width)**2
    return 2 if cost < 10**10 else 1


def randomized_gram_eigh(records, row_map, nactive, k, seed, active_rows=None, dim=None,
                         tol_mlsvd=None, L=None, output_limit=None, profile=False):
    """
    Approximate the leading eigenpairs of the active unfolding Gram matrix.

    The algorithm uses a randomized range finder with 10 oversampling vectors and 2 power iterations, followed by the 
    Rayleigh-Ritz projection. These parameters follow those of the original randomized SVD in Tensor Fox. Every Gram 
    multiplication processes the sparse fibers in one pass.

    Parameters
    ----------
    records : structured array, memmap or compressed fiber records
        Sparse entries grouped by fiber keys.

    row_map : 1-D integer array
        Map from original unfolding rows to active-row indices.

    nactive : int
        Number of active unfolding rows.

    k : int
        Number of dominant eigenpairs to extract, at most nactive.

    seed : int
        Seed for the local Gaussian random number generator.

    active_rows, dim : array and int or None
        Optional original row positions and dimension for direct factor construction.

    tol_mlsvd, L : float and int or None
        Optional original truncation criterion, applied before constructing eigenvectors.

    output_limit : int or None
        Optional explicit truncation of the output factor, without changing the computed spectrum.

    profile : bool
        Report the time and resident memory of each out-of-core Gram product.

    Returns
    -------
    eigenvalues : float 1-D array
        Approximate leading eigenvalues in descending order.

    vectors : float 2-D array
        Corresponding orthonormal eigenvectors in active-row coordinates.
    """

    n_oversamples = 10
    width = min(nactive, k + n_oversamples)
    rng = np.random.default_rng(seed)
    M = 8*int(nactive)*int(width)
    P = 8*int(width)**2
    aux.check_memory(max(2*M + P, M + 5*P), 'Randomized Gram eigendecomposition')
    Q = rng.standard_normal((nactive, width))

    # Reduce the number of power iterations when Gram products and basis factorizations become computationally expensive.
    n_iter = _gram_power_iterations(len(records), nactive, width)

    # The external MLSVD contract is independent of where its sorted fibers
    # reside. Keep the bounded factor construction and QR/LU path even for RAM.
    external = active_rows is not None or isinstance(records, (np.memmap, crt.CompressedFiberRecords))

    def gram(X, label):
        t0 = time.time()
        Y = (crt.gram_active_matmat_out_of_core(records, row_map, X) if external else
             crt.gram_active_matmat_csr(records, row_map, X))
        if profile and external:
            print(f"    [profile] Implicit Gram product {label}: {time.time()-t0:.3f} seconds | RAM: {aux.memory_usage():.3f} GiB")
        return Y

    for i in range(n_iter):
        Y = gram(Q, i+1)
        del Q

        if external:
            Y = np.asfortranarray(Y)
            Q = gram_lu_basis(Y)
            del Y
            Q = np.ascontiguousarray(Q)
        else:
            Q, U_lu = lu(Y, permute_l=True, overwrite_a=True)
            del Y, U_lu

    Y = gram(Q, n_iter+1)
    del Q
    Y = np.asfortranarray(Y)

    if external:
        Q = qr_basis(Y, block_size=1000000)
        del Y
    else:
        Q, R_qr = qr(Y, mode='economic', overwrite_a=True)
        del Y, R_qr

    Q = np.ascontiguousarray(Q)
    GQ = gram(Q, n_iter+2)
    B = Q.T @ GQ
    del GQ

    if external:
        # Symmetrize in place, using a vector rather than a second square matrix.
        for j in range(len(B)):
            values = (B[j, j+1:] + B[j+1:, j])*0.5
            B[j, j+1:] = values
            B[j+1:, j] = values
    else:
        B = (B + B.T)*0.5

    eigenvalues, V = np.linalg.eigh(B)
    del B
    indices = np.argsort(eigenvalues)[::-1][:k]
    eigenvalues = eigenvalues[indices]

    if not external:
        return eigenvalues, Q @ V[:, indices]

    # Determine the retained eigenvectors before multiplying by Q. The full randomized subspace and the original 
    # truncation criterion are unchanged.
    if tol_mlsvd is not None:
        sigma = np.sqrt(np.maximum(eigenvalues, 0.0))
        _, _, _, retained = clean_compression(np.empty((0, k)), sigma, np.empty((k, 0)), tol_mlsvd, L)
        eigenvalues = eigenvalues[:retained].copy()
        indices = indices[:retained]

    if output_limit is not None:
        indices = indices[:output_limit]
    V = V[:, indices]

    if active_rows is None or dim == nactive:
        return eigenvalues, Q @ V

    # Scatter eigenvectors directly into the final factor, in row blocks. Inactive rows remain zero. Do not allocate a 
    # second complete factor.
    aux.check_memory(8*int(dim)*len(indices), 'Compression matrix')
    vectors = np.zeros((dim, len(indices)), dtype=np.float64)
    block_size = max(1, (8*1024**2)//max(8, 8*len(indices)))

    for start in range(0, nactive, block_size):
        stop = min(start+block_size, nactive)
        vectors[active_rows[start:stop], :] = Q[start:stop, :] @ V

    return eigenvalues, vectors


def can_use_in_memory_multilin_mult(UT, data, idxs, memory_fraction=0.5):
    """
    Estimate whether in-memory sparse multilinear multiplication is feasible.
    """

    L = len(UT)
    N = len(data)
    b = idxs.dtype.itemsize
    ranks = [u.shape[0] for u in UT]

    input_bytes = data.nbytes + idxs.nbytes
    core_bytes = 8 * mlinalg.multiply_dims(ranks)
    intermediate_bytes = 8 * N * ranks[-1]
    auxiliary_bytes = N * (4*b*L + 16)

    required = input_bytes + core_bytes + intermediate_bytes + auxiliary_bytes
    available = psutil.virtual_memory().available

    return required <= memory_fraction * available


def _mlsvd_shortcut_modes(dims, components, nnz, options):
    """
    Select identity bases using metadata only, before any fiber sorting. A mode l is eligible if its requested component 
    count c_l equals its original dimension I_l and no explicit truncation reduces that dimension. The auto policy uses 
    two independent criteria:

        G_l = 4 * nnz * I_l * q_l

        gamma_l = I_l / (prod_{j != l}(c_j))**(1/(L-1))

    where G_l estimates the avoided FLOPs from implicit Gram products, assuming all rows are active, and q_l is the 
    number of Gram products:

        q_l = 4 if nnz * I_l + I_l**3 < 10**10 else 3

    The shortcut is enabled for an eligible mode if either

        G_l > 10**12 or gamma_l < 0.5.

    The dimensional criterion is evaluated using the equivalent integer inequality

        (2 * I_l)**(L-1) < prod_{j != l}(c_j)

    to avoid integer overflow and floating-point rounding at the threshold. All requested component counts are 
    considered before spectral or explicit output truncation.
    """

    L = len(dims)
    policy = options.mlsvd_shortcut
    trunc_dims = options.trunc_dims

    # Convert NumPy integers before taking products and powers.
    components = [int(c) for c in components]
    total_components = mlinalg.multiply_dims(components)
    shortcuts = []

    for l, d in enumerate(dims):
        dim = int(d)
        eligible = (components[l] == dim and
                    (type(trunc_dims) != list or trunc_dims[l] >= dim))
        skip = False
        if eligible:
            if policy is True:
                skip = True
            elif policy == 'auto':
                n_products = _gram_power_iterations(nnz, dim, dim) + 2
                gram_flops = 4*int(nnz)*dim*n_products
                # gamma < 0.5 iff (2*dim)**(L-1) < prod(other components). This equivalent integer test avoids overflow 
                # and rounding at the strict threshold, without computing a geometric mean.
                asymmetric = L > 1 and (2*dim)**(L-1) < total_components//dim
                skip = gram_flops > 10**12 or asymmetric

            if options.display in (2, 3, 4):
                if not skip:
                    print(f'    Mode {l+1} is eligible for the MLSVD shortcut. Set mlsvd_shortcut=True to skip its spectral decomposition.')
                elif policy == 'auto':
                    print(f'    MLSVD shortcut automatically enabled for mode {l+1}.')
        shortcuts.append(skip)

    return shortcuts


def mlsvd_out_of_core(data, idxs, dims, R, options, fallback_ranks, ordering=None):
    """
    Compute a truncated MLSVD of a sparse tensor without explicit unfoldings.
    Each unfolding is compressed using a randomized eigendecomposition of its implicit Gram matrix, restricted to the
    rows containing entries. In-memory tensors use the grouped sparse multilinear multiplication to compute the core,
    while memory-mapped tensors use the out-of-core implementation. Fibers are sorted in RAM for ordinary arrays and
    in bounded runs for memory-mapped arrays. The final sorted fibers stay in RAM when the uncompressed size fits
    the memory policy, or in indexed Zstandard frames on disk. The compressed core and factor matrices remain in RAM.
    
    Disk exhaustion is reported during compressed writes, since the actual compression ratio cannot be known in
    advance. Temporary files are cleaned on exit, including on errors.
    
    In-memory tensors use the grouped sparse multilinear multiplication to compute the core. Memory-mapped tensors use 
    the same routine when the estimated memory requirement is sufficiently low, and otherwise use the out-of-core 
    implementation.

    Parameters
    ----------
    data : 1-D float array or memmap
        Nonzero tensor values, in the same order as the rows of idxs.

    idxs : 2-D integer array or memmap
        Zero-based coordinates of the nonzero entries, in physical mode order.

    dims : sequence of ints
        Dimensions of the tensor in logical mode order.

    R : int
         Reference rank used to determine the number of singular components computed in each mode. For sparse tensors, 
         the multilinear rank may exceed R.

    options : class
        Options from make_options, including truncation parameters and out_of_core_tempdir for intermediate files.

    fallback_ranks : list
         Compression ranks to use when the original MLSVD rank heuristic exceeds the available memory budget. An empty 
         list means that the original heuristic is used. Ignored when svd_n_components is explicitly specified by the 
         user.

    ordering : sequence of ints or None
        Physical column indices for the logical modes. None means the coordinates already follow the logical mode order.

    Returns
    -------
    S : float ndarray
        Dense compressed core of the MLSVD.

    U : list of float 2-D arrays
        Orthogonal compression matrices in logical mode order.

    sigmas : list of float 1-D arrays
        Singular values computed for each mode. Modes skipped by mlsvd_shortcut contain NaNs, since their singular
        values are not computed.
    """

    if ordering is None:
        ordering = np.arange(len(dims))
    
    L = len(dims)
    out_of_core = isinstance(data, np.memmap) or isinstance(idxs, np.memmap)
    profile = options.profile

    if type(options.trunc_dims) == list and len(options.trunc_dims) != L:
        raise ValueError('trunc_dims must contain one entry per tensor mode.')
    
    if len(data) == 0:
        raise ValueError('Out-of-core MLSVD requires nonzero entries.')
    
    tol_mlsvd = options.tol_mlsvd
    if type(tol_mlsvd) == list:
        tol_mlsvd = tol_mlsvd[0 if L > 3 else 1]

    components = []
    for l in range(L):
        dim = int(dims[l])

        if options.svd_n_components is None:
            if len(fallback_ranks) == 0:
                low_rank = min(R, dim)
                n_components = max(1, int(max(L, np.log10(dim * dim * L)) * low_rank / 2))
            else:
                n_components = fallback_ranks[l]
        else:
            n_components = int(options.svd_n_components)

        n_components = min(n_components, dim)

        if n_components < 1:
            raise ValueError('Out-of-core number of SVD components must be positive.')
        
        components.append(n_components)
    # Resolve the policy once, with all requested component counts available.
    needs_sort = [not skip for skip in _mlsvd_shortcut_modes(dims, components, len(data), options)]

    # Determine whether sorted fiber reuse can accelerate sparse multilinear multiplication.
    free, reuse_mode = select_fiber_reuse(data, idxs, dims, ordering, components, needs_sort, options)

    # Raw-size disk reservations would incorrectly reject highly compressible tensors.
    # Compressed writes report actual disk exhaustion and TemporaryDirectory cleans up.
    sort_directory = (options.out_of_core_tempdir or tempfile.gettempdir()) if out_of_core else None
    if reuse_mode is not None:
        print(f'    Sorted fiber reuse enabled for sparse multilinear multiplication (unfolding mode {reuse_mode+1}).')

    U, sigmas = [], []
    retained = None
    retained_records = None
    with ExitStack() as retained_stack:
        for l in range(L):
            dim = int(dims[l])
            n_components = components[l]
            if options.display != 0 and options.display != 5:
                print('    Compressing unfolding mode', l+1, '(out-of-core)' if out_of_core else '(in-memory)')

            if profile:
                start = time.time()
            # The identity basis requires neither sorting nor eigendecomposition.
            if not needs_sort[l]:
                Ul = np.eye(dim)
                sigma = np.full(dim, np.nan)
            else:
                if l == reuse_mode:
                    retained = tempfile.TemporaryDirectory(dir=sort_directory, prefix='tensorfox_mlsvd_')
                    retained_stack.callback(retained.cleanup)
                    temporary = nullcontext(retained.name)
                else:
                    temporary = tempfile.TemporaryDirectory(dir=sort_directory, prefix='tensorfox_mlsvd_') if out_of_core else nullcontext()
                with temporary as directory:
                    if out_of_core:
                        records = crt.sorted_fibers(data, idxs, l, ordering, directory, profile=profile, dims=dims,
                                                    first_key=free if l == reuse_mode else None)
                    else:
                        records = crt.sorted_fibers_in_memory(data, idxs, l, ordering, profile=profile)
                    try:
                        if out_of_core:
                            t0 = time.time()
                            active_rows = np.flatnonzero(crt.active_fiber_rows_out_of_core(records, dim))
                            if profile:
                                print(f"    [profile] Active unfolding rows: {time.time()-t0:.3f} seconds | RAM: {aux.memory_usage():.3f} GiB")
                        else:
                            active_rows = np.flatnonzero(crt.active_fiber_rows(records, dim))
                        nactive = len(active_rows)
                        row_map = np.full(dim, -1, dtype=np.int64)
                        row_map[active_rows] = np.arange(nactive)
                        n_components_eff = min(n_components, nactive)
                        if out_of_core:
                            limit = options.trunc_dims[l] if type(options.trunc_dims) == list else None
                            eigenvalues, Ul = randomized_gram_eigh(records, row_map, nactive, n_components_eff, seed=l,
                                                                  active_rows=active_rows, dim=dim, tol_mlsvd=tol_mlsvd,
                                                                  L=L, output_limit=limit, profile=profile)
                            sigma = np.sqrt(np.maximum(eigenvalues, 0.0))
                        else:
                            eigenvalues, vectors = randomized_gram_eigh(records, row_map, nactive, n_components_eff, seed=l)
                            sigma = np.sqrt(np.maximum(eigenvalues, 0.0))
                            Ul = np.zeros((dim, n_components_eff), dtype=np.float64)
                            Ul[active_rows, :] = vectors
                            del vectors
                            Ul, sigma, _, _ = clean_compression(Ul, sigma, np.empty((len(sigma), 0)), tol_mlsvd, L)
                        del active_rows, row_map, eigenvalues
                    finally:
                        # A retained array or indexed file descriptor stays alive
                        # through the core contraction. Readers are scoped to each pass.
                        if out_of_core and l == reuse_mode:
                            retained_records = records
                        del records

            U.append(Ul)
            sigmas.append(sigma)
            if profile:
                end = time.time()
                print(f"    [profile] MLSVD implicit Gram compression mode {l+1}: {round(end - start, 7)} seconds | RAM: {aux.memory_usage():.3f} GiB")

        UT = [u.T for u in U]
        use_in_memory = can_use_in_memory_multilin_mult(UT, data, idxs) if out_of_core else True

        if out_of_core and not use_in_memory:
            aux.release_cache(data, idxs)

            if options.display != 0 and options.display != 5:
                print('    Computing sparse multilinear multiplication (out-of-core)')
            if profile:
                start = time.time()
            if retained_records is not None:
                print('    [profile] Reusing sorted fibers from unfolding mode', reuse_mode+1)
                try:
                    S = mlinalg.sparse_multilin_mult_out_of_core(UT, data, idxs, ordering,
                                                                sorted_records=retained_records, sorted_mode=reuse_mode,
                                                                sorted_free=free, profile=profile)
                finally:
                    retained_records = None
                    retained.cleanup()
            else:
                S = mlinalg.sparse_multilin_mult_out_of_core(UT, data, idxs, ordering, profile=profile)
            if profile:
                end = time.time()
                print(f"    [profile] MLSVD sparse multilinear multiplication (out-of-core): {round(end - start, 7)} seconds | RAM: {aux.memory_usage():.3f} GiB")
            aux.release_cache(data, idxs)
        else:
            if retained_records is not None:
                retained_records = None
                retained.cleanup()

            if out_of_core and options.display != 0 and options.display != 5:
                print('    Switching to in-memory sparse multilinear multiplication: estimated memory requirement is sufficiently low.')

            if options.display != 0 and options.display != 5:
                print('    Computing sparse multilinear multiplication (in-memory)')
            if profile:
                start = time.time()

            if not np.array_equal(ordering, np.arange(L)):
                idxs = idxs[:, ordering]

            S = mlinalg.sparse_multilin_mult(UT, data, idxs, dims, profile=profile)

            if profile:
                end = time.time()
                print(f"    [profile] MLSVD sparse multilinear multiplication (in-memory): {round(end - start, 7)} seconds | RAM: {aux.memory_usage():.3f} GiB")
            
    return S, U, sigmas


def check_disk_space(required, stage, sort_directory):
    available = shutil.disk_usage(sort_directory).free
    if available < required:
        sys.exit(
            f'Insufficient disk space for out-of-core MLSVD ({stage}).\n'
            f'    Directory: {sort_directory}\n'
            f'    Available: {available/1024**3:.3f} GiB\n'
            f'    Required:  {required/1024**3:.3f} GiB\n'
            f'    Missing:   {(required-available)/1024**3:.3f} GiB'
        )


def select_fiber_reuse(data, idxs, dims, ordering, components, needs_sort, options):
    """
    Select the free mode and retained unfolding independently of the available disk space.
    """

    L = len(dims)
    free = min(range(L), key=lambda j: (dims[j], j))

    if L < 3 or not (isinstance(data, np.memmap) or isinstance(idxs, np.memmap)):
        return free, None
    
    if not needs_sort[free]:
        if options.display > 1 and options.display != 5:
            print('    Sorted fiber reuse disabled: free mode uses the identity basis. Using standard sparse multilinear multiplication.')
        return free, None
    
    candidates = [j for j in range(L) if j != free and needs_sort[j]]

    if not candidates:
        if options.display > 1 and options.display != 5:
            print('    Sorted fiber reuse disabled: no eligible unfolding to retain. Using standard sparse multilinear multiplication.')
        return free, None

    # Prefer an unfolding that already has the free mode as its first key; otherwise retain the latest candidate.
    candidate = max(candidates, key=lambda j: (next(k for k in range(L) if k != j) == free, j))
    ranks = [min(k, options.trunc_dims[j]) if type(options.trunc_dims) == list else k for j, k in enumerate(components)]
    factor_bytes = 8*sum(int(d)*int(k) for d, k in zip(dims, ranks))
    core_bytes = 8*mlinalg.multiply_dims(ranks)
    available = psutil.virtual_memory().available-factor_bytes-core_bytes
    budget, block_size, _ = mlinalg.core_workspace(available, data, idxs, L, mlinalg.SPARSE_CORE_BLOCK_SIZE)

    if budget < 4096:
        if options.display > 1 and options.display != 5:
            print('    WARNING: Insufficient estimated RAM workspace for sorted fiber reuse.')
            print(f'        Available workspace: {budget:,} bytes | Required: 4,096 bytes')
            print('        Using standard sparse multilinear multiplication, which may be significantly slower.')
        return free, None
    
    if min(ranks) <= 0 or ranks[free] <= 1:
        return free, None
    
    # A retained file must have enough entries per global slice to benefit from grouping.
    # If the original input already groups well, this also avoids an unnecessary sample of sorted data.
    if len(data) < 8*int(dims[free]) and not mlinalg.core_grouping_worthwhile(idxs, int(ordering[free]), block_size):
        if options.display > 1 and options.display != 5:
            print('    Sorted fiber reuse disabled: too few entries per estimated slice. Using standard sparse multilinear multiplication.')
        return free, None
    if not mlinalg.fragmented_core_slices(idxs, int(ordering[free]), dims[free], block_size, ranks, free_mode=free):
        if options.display > 1 and options.display != 5:
            print('    Sorted fiber reuse disabled: estimated fragmentation benefit is insufficient. Using standard sparse multilinear multiplication.')
        return free, None
    return free, candidate


def memory_rank_heuristic(dims, R, memory_fraction=0.5):
    """
    Estimate the MLSVD core memory usage and determine fallback ranks when the original rank heuristic exceeds the
    available RAM budget. First reduce the ranks down to min(R, I_l), and then, if necessary, down to 2.
    Returns an empty list if no fallback is needed.
    """

    L = len(dims)

    # Estimate the compressed dimension of each mode.
    k = [min(int(d), max(1, int(max(L, log10(int(d)**2 * L)) * min(R, int(d)) / 2))) for d in dims]

    # Estimate the memory required by the dense compressed core (float64).
    required_memory = 8 * mlinalg.multiply_dims(k)
    required_memory_gib = round(required_memory / 1024**3, 1)

    # Reserve part of the available RAM for intermediate computations.
    available_memory = psutil.virtual_memory().available * memory_fraction

    # No fallback is needed if the original ranks fit in memory.
    if required_memory <= available_memory:
        return [], required_memory_gib

    # First fallback: reduce the ranks down to min(R, I_l).
    i = 1
    min_ranks = [min(R, int(d)) for d in dims]
    while True:
        ranks = [max(min(R, int(d)), v // 2**i) for v, d in zip(k, dims)]
        required_memory = 8 * mlinalg.multiply_dims(ranks)

        if required_memory <= available_memory:
            return ranks, required_memory_gib

        if ranks == min_ranks:
            break
        i += 1

    # Second fallback: reduce the ranks down to 2.
    i = 1
    while True:
        ranks = [max(2, r // 2**i) for r in min_ranks]
        required_memory = 8 * mlinalg.multiply_dims(ranks)

        if required_memory <= available_memory:
            return ranks, required_memory_gib

        if all(r == 2 for r in ranks):
            required_memory_gib_tmp = round(required_memory / 1024**3, 1)
            raise MemoryError(f'Insufficient memory to store the MLSVD core with all ranks equal to 2 ({required_memory_gib_tmp} GiB).')

        i += 1

    return [], required_memory_gib
