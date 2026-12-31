"""
 Conversion Module
 =================
 This module cares about converting objects into another objects.
"""

# Python modules
import os
import gzip
import math
import time
import random
from pathlib import Path
from itertools import islice, chain
from contextlib import contextmanager, nullcontext
import numpy as np
from numpy import empty, array, zeros, arange, prod, int64, uint64, dot, sign, float64, nonzero
from numpy.linalg import norm
from numpy.random import randn
import numba
from numba import njit
from scipy.sparse import coo_matrix


# Tensor Fox modules
import TensorFox.Critical as crt
import TensorFox.MultilinearAlgebra as mlinalg
from TensorFox.Auxiliar import OUT_OF_CORE_CHUNK_SIZE


def x2cpd(x, factors, eq=True):
    """
    Given the point x (the flattened CPD), this function breaks it in parts to form the factors of the CPD.
    
    Parameters
    ----------
    x : float 1-D array

    factors : list of 2-D arrays
        Factors matrices to be updated.
        
    Returns
    -------
    factors : list of 2-D arrays
    """ 

    R = factors[0].shape[1]
    L = len(factors)

    s = 0
    for l in range(L):
        dim = factors[l].shape[0]
        for r in range(R):
            factors[l][:, r] = x[s: s+dim]
            s += dim
    
    if eq:        
        factors = equalize(factors, R)
          
    return factors


def cpd2tens(factors):
    """
    Converts the factor matrices to tensor in coordinate format using a Khatri-Rao product formula.

    Parameters
    ----------
    factors : list of 2-D arrays
        The factor matrices.

    Returns
    -------
    T_approx : float L-D array
        Tensor (factors[0],...,factors[L-1])*I in coordinate format. 
    """

    L = len(factors)
    dims = [factors[l].shape[0] for l in range(L)]
    M = factors[1]
   
    for l in range(2, L):
        N = empty((M.shape[0]*factors[l].shape[0], M.shape[1]))
        M = mlinalg.khatri_rao(factors[l], M, N)

    T1_approx = dot(factors[0], M.T)
    T_approx = foldback(T1_approx, dims, 1)

    return T_approx
    
    
def cpd2sparsetens(factors, idxs, dims):
    """
    Converts the factor matrices to tensor in sparse coordinate format.

    Parameters
    ----------
    factors : list of 2-D arrays
        The factor matrices.

    idxs : 2-D array
        For each row idxs[i, :], the program will return the value of T[idxs[i, :]].

    dims : 1-D array
        The dimensions of T.        

    Returns
    -------
    T_approx : float 1-D array
        The tensor values in sparse coordinate format, following the same order of idxs.
    """
    
    R = factors[0].shape[1]
    L = len(dims)
    nnz = len(idxs)
    
    if nnz == 0:
        return []
        
    return crt.sparse_fastnorm_computations(idxs, factors, R, L, nnz)


def cpd2unfold1(T1_approx, factors):
    """
    Converts the factor matrices to the first unfolding of the corresponding tensor.

    Parameters
    ----------
    factors : list of 2-D arrays
        The factor matrices.

    Returns
    -------
    T1_approx : float 2-D array
        First unfolding of T_approx, where T_approx is (factors[0],...,factors[L-1])*I in coordinate format.
    """

    if T1_approx.flags.f_contiguous:
        fs = factors[::-1]
        out = T1_approx.T
    else:
        fs = [factors[0]] + factors[:0:-1]
        out = T1_approx

    L = len(fs)
    R = fs[0].shape[1]
    split = mlinalg.balanced_split(tuple(W.shape[0] for W in fs))

    A = fs[0]
    for l in range(1, split):
        A = (A[:, None, :] * fs[l][None, :, :]).reshape(-1, R)

    B = fs[split]
    for l in range(split+1, L):
        B = (B[:, None, :] * fs[l][None, :, :]).reshape(-1, R)

    np.dot(A, B.T, out=out.reshape(A.shape[0], B.shape[0]))

    return T1_approx


def cpd_error(T, factors, Tsize=None, block_bytes=None):
    """
    Computes the Frobenius norm of the difference between a tensor T and its CPD approximation. The approximation is 
    computed in blocks using Khatri-Rao products and matrix multiplications, avoiding the allocation of the entire 
    approximated tensor.

    Parameters
    ----------
    T : float 2-D array
        First unfolding of T.

    factors : list of 2-D arrays
        The factor matrices.

    Tsize : float
        Frobenius norm of T.

    block_bytes : int or None, optional
        Maximum size in bytes of each block of the approximated tensor, unless a single row exceeds this size. If None 
        (default), the block size is determined automatically based on the dimensions of the Khatri-Rao products and the 
        number of Numba threads. The automatic selection ranges from 16 MiB to 128 MiB.

    Returns
    -------
    error : float
        Frobenius norm of the difference between T and (factors[0],...,factors[L-1])*I.
    """

    # Arrange the factors according to the memory layout of the unfolding.
    if T.flags.f_contiguous:
        fs = factors[::-1]
        T = T.T
    else:
        fs = [factors[0]] + factors[:0:-1]

    L = len(fs)
    R = fs[0].shape[1]
    split = mlinalg.balanced_split(tuple(W.shape[0] for W in fs))

    # Split the factors into two Khatri-Rao products.
    A = fs[0]
    for l in range(1, split):
        A = (A[:, None, :] * fs[l][None, :, :]).reshape(-1, R)

    B = fs[split]
    for l in range(split+1, L):
        B = (B[:, None, :] * fs[l][None, :, :]).reshape(-1, R)

    # Use the data type of the matrix product rather than that of T.
    dtype = np.result_type(A.dtype, B.dtype)
    row_bytes = B.shape[0]*dtype.itemsize

    # Choose a block size between 16 and 128 MiB, providing enough
    # rows for parallel processing whenever possible.
    if block_bytes is None:
        target = max(16*1024**2, min(A.shape[0], 4*numba.get_num_threads())*row_bytes)
        block_bytes = min(128*1024**2, 1 << (target-1).bit_length())

    # Reshape the unfolding to match the dimensions of A @ B.T.
    T = T.reshape(A.shape[0], B.shape[0])

    # Compute the residual using the norm identity when numerical cancellation is not significant.
    if Tsize is not None and T.dtype == A.dtype == B.dtype == np.float64:
        G = np.ones((R, R))

        for W in fs:
            G *= W.T @ W

        model_norm_sq = np.sum(G)
        inner_product = np.einsum('ij,ij->', A, T @ B)
        error_sq = Tsize**2 + model_norm_sq - 2*inner_product

        # Estimate the scale of the terms involved in the subtraction.
        scale = (Tsize + np.sum(np.sqrt(G.diagonal())))**2

        if np.isfinite(error_sq) and error_sq > 1e-6 * scale:
            return np.sqrt(error_sq)

    # Allocate a reusable buffer containing at least one row.
    rows = max(1, min(A.shape[0], block_bytes//row_bytes))
    buffer = np.empty((rows, B.shape[0]), dtype=dtype)

    # Accumulate the squared residual without constructing the full approximation.
    s = 0.0
    for i in range(0, A.shape[0], rows):
        j = min(i+rows, A.shape[0])
        C = buffer[:j-i]
        np.dot(A[i:j], B.T, out=C)
        s += crt.squared_residual(T[i:j], C)

    return np.sqrt(s)


def dense_cpd_error(T, factors):
    """
    Compute the Frobenius norm of the residual of a dense CPD. Reuse the physical mode ordering when possible,
    and selectively repack moderately sized tensors to reduce the Khatri-Rao workspace.
    """
    
    order = tuple(sorted(range(T.ndim), key=lambda i: abs(T.strides[i]), reverse=True))
    view = T.transpose(order)
    
    if view.flags.c_contiguous:
        T = view
        factors = [factors[i] for i in order]
    if T.nbytes <= 128*1024**2 and T.ndim <= 12:
        if T.flags.f_contiguous and not T.flags.c_contiguous:
            T = T.T
            factors = factors[::-1]
        if T.flags.c_contiguous:
            dims = T.shape
            total = math.prod(dims)
            split = mlinalg.balanced_split(dims)
            p = math.prod(dims[:split]); q = total//p
            old_cost = p+q
            best = (old_cost, tuple(range(T.ndim)))
            # Every bipartition once; preserve order inside both groups.
            for mask in range(1, (1<<T.ndim)-1, 2):
                left = tuple(i for i in range(T.ndim) if mask & (1<<i))
                right = tuple(i for i in range(T.ndim) if not mask & (1<<i))
                p = math.prod(dims[i] for i in left)
                cost = p+total//p
                if cost < best[0]:
                    best = (cost, left+right)
            saved = (old_cost-best[0])*factors[0].shape[1]*factors[0].dtype.itemsize
            if best[0]*2 <= old_cost and saved >= T.nbytes:
                T = np.ascontiguousarray(T.transpose(best[1]))
                factors = [factors[i] for i in best[1]]
                
    block_bytes = 128*1024**2
    if T.flags.c_contiguous:
        T1 = T.ravel(order='C').reshape((T.shape[-1], -1), order='F')
        return cpd_error(T1, factors[::-1], block_bytes=block_bytes)
    elif T.flags.f_contiguous:
        T1 = T.reshape((T.shape[0], -1), order='F')
        return cpd_error(T1, factors, block_bytes=block_bytes)
    else:
        T1 = unfold_C(T, 1)
        return cpd_error(T1, factors, block_bytes=block_bytes)


def sparse2dense(data, idxs, dims):
    """
    Given the variables defining a sparse tensor, this function computes its dense representation.

    Parameters
    ----------
    data : float 1-D arrays
        data[i] is the nonzero value of the tensor at index idxs[i, :].

    idxs : int 2-D array
        Let nnz be the number of nonzero entries of the tensor. Then idxs is an array
        of shape (nnz, L) such that idxs[i, :] is the index of the i-th nonzero entry.

    dims : list or tuple
        The dimensions (shape) of the tensor.

    Returns
    -------
    T_dense : L-D array
        Dense representation of the tensor.
    """

    data = array(data)
    idxs = array(idxs)
    T1 = sparse_unfold(data, idxs, dims, 1)
    T1_dense = T1.toarray()
    T_dense = foldback(T1_dense, dims, 1)

    return T_dense
    
    
def dense2sparse(T):
    """
    Given a dense tensor, this function computes its sparse representation.
    
    Parameters
    ----------
    T_dense : L-D array
        Dense representation of the tensor.

    Returns
    -------
    data : float 1-D arrays
        data[i] is the nonzero value of the tensor at index idxs[i, :].

    idxs : int 2-D array
        Let nnz be the number of nonzero entries of the tensor. Then idxs is an array
        of shape (nnz, L) such that idxs[i, :] is the index of the i-th nonzero entry.

    dims : list or tuple
        The dimensions (shape) of the tensor.
    """
    
    dims = T.shape
    L = len(dims)
    nnz = nonzero(T)
    idxs = []
    data = []

    for i in range(len(nnz[0])):
        idxs.append([nnz[l][i] for l in range(L)])
        data.append(T[tuple(idxs[i])])

    return [array(data), array(idxs), list(dims)]


def unfold(T, mode):
    """
    Computes any unfolding of a tensor up to order L = 12. 
    
    Parameters
    ----------
    T : float L-D array
        The mode we are interested in. Note that 1 <= mode <= L.
        
    Returns
    -------
    Tl : 2-D array with Fortran order
        The requested unfolding of T.
    """
 
    dims = T.shape
    L = len(dims)
    Tl = empty((dims[mode-1], mlinalg.multiply_dims(dims)//dims[mode-1]), order='F')
    func_name = "unfold" + str(mode) + "_order" + str(L)
    Tl = getattr(crt, func_name)(T, Tl, tuple(dims))

    return Tl


def unfold_C(T, mode):
    """
    Computes any unfolding of a tensor up to order L = 12. 
    
    Parameters
    ----------
    T : float L-D array
        The mode we are interested in. Note that 1 <= mode <= L.
        
    Returns
    -------
    Tl : 2-D array with C order
        The requested unfolding of T.
    """
 
    dims = T.shape
    L = len(dims)
    Tl = empty((dims[mode-1], mlinalg.multiply_dims(dims)//dims[mode-1]))
    func_name = "unfold" + str(mode) + "_order" + str(L)
    Tl = getattr(crt, func_name)(T, Tl, tuple(dims))

    return Tl


def sparse_unfold(data, idxs, dims, mode):
    """
    Computes any unfolding of a sparse L-th order tensor. 
    
    Parameters
    ----------
    data : float 1-D arrays
        data[i] is the nonzero value of the tensor at index idxs[i, :].

    idxs : int 2-D array
        Let nnz be the number of nonzero entries of the tensor. Then idxs is an array
        of shape (nnz, L) such that idxs[i, :] is the index of the i-th nonzero entry.

    dims : list or tuple
        The dimensions (shape) of the tensor.

    mode : int
        The mode we are interested in. Note that 1 <= mode <= L.
        
    Returns
    -------
    Tl : csr matrix
        Sparse representation (in compressed sparse row format) of the requested unfolding.
    """
    
    L = len(dims)
    idx = list(arange(L))
    idx.remove(mode-1)
    K = [0 for l in range(L)]
    dims = [int(dim) for dim in dims]

    c = 0
    for l in range(L):
        if l == mode-1:
            K[l] = 0
        else:
            s = 1
            for ll in range(c):
                s *= int(dims[idx[ll]])
            K[l] = s
            c += 1
    
    rows = idxs[:, mode-1]
    cols = np.sum(array(K, dtype=uint64) * array(idxs, dtype=uint64), axis=1, dtype=uint64)
    Tl = coo_matrix((data, (rows, cols)), shape=(dims[mode-1], mlinalg.multiply_dims(dims)//dims[mode-1]))
    Tl = Tl.tocsr()

    return Tl


def foldback(Tl, dims, mode):
    """
    Computes the tensor with dimension dims given an unfolding with its mode. 
    """

    dims = tuple(dims)
    m = mode - 1
    shape = (dims[m],) + dims[:m] + dims[m+1:]
    
    return np.moveaxis(Tl.reshape(shape, order='F'), 0, m)


def normalize(factors):
    """ 
    Normalize the columns of the factors to have unit column norm and scale Lambda accordingly. This function returns 
    Lambda and the normalized factors. 
    """

    R = factors[0].shape[1]
    Lambda = zeros(R)
    L = len(factors)
    new_factors = factors.copy()
    
    for r in range(R):
        norms = zeros(L)
        for l in range(L):
            W = factors[l]
            norms[l] = norm(W[:, r])
            W[:, r] = W[:, r]/norms[l]
            # Update factor matrix.
            new_factors[l] = W
        Lambda[r] = prod(norms)
        
    return Lambda, new_factors


def denormalize(Lambda, factors):
    """
    By undoing the normalization of the factors this function makes it unnecessary the use of the diagonal tensor
    Lambda. 
    """

    R = Lambda.size
    L = len(factors)
    new_factors = [zeros(factors[l].shape) for l in range(L)]

    for r in range(R):
        a = abs(Lambda[r])**(1/L)
        new_factors[0][:, r] = sign(Lambda[r]) * a * factors[0][:, r]
        for l in range(1, L):
            new_factors[l][:, r] = a * factors[l][:, r]

    return new_factors


def equalize(factors, R):
    """ 
    Let W[0], ..., W[L-1] = factors. After a Gauss-Newton iteration we have an approximated CPD with factors 
    W[0]_r ⊗ ... ⊗ W[L-1]_r. They may have very different magnitudes and this can have effect on the convergence 
    rate. To improve this we try to equalize their magnitudes by introducing scalars a_0, ..., a_{L-1} such that 
    W[0]_r ⊗ ... ⊗ W[L-1]_r = (a_0*W[0]_r) ⊗ ... ⊗ (a_{L-1}*W[L-1]_r) and ‖a_0*W[0]_r‖ = ... = ‖a_{L-1}*W[L-1]_r‖. 
    Note that we must have a_0*...*a_{L-1} = 1.
    
    To find good values for the a_l's, we can search for critical points of the function 
    f(a_0,...,a_{L-1}) = sum_{i, j=0...L-1} (‖a_i*W[i]_r‖-‖a_j*W[j]_r‖)^2 .
    Using Lagrange multipliers we find the solution::

        a_0 = (‖W[0]_r‖*...*‖W[L-1]_r‖)^(1/L)/‖W[0]_r‖,
        ...
        a_L = (‖W[0]_r‖*...*‖W[L-1]_r‖)^(1/L)/‖W[L-1]_r‖.
    We can see that this solution satisfy the conditions mentioned.
    """
    
    L = len(factors)
    
    for r in range(R):
        norm_r = array([norm(factors[l][:, r]) for l in range(L)])
        if prod(norm_r) != 0.0:
            numerator = prod(norm_r)**(1/L)
            for l in range(L):
                factors[l][:, r] = (numerator/norm_r[l]) * factors[l][:, r]
            
    return factors


def change_sign(factors):
    """
    After the CPD is computed it may be interesting that each vector of a rank one term is as positive as possible, in
    the sense that its mean is positive. If two vectors in the same rank one term have negative mean, then we can
    multiply both by -1 without changing the tensor.
    """
    
    L = len(factors)
    R = factors[0].shape[1]
    
    for r in range(R):
        parity = 0
        for l in range(L):
            if factors[l][:, r].mean() < 0:
                factors[l][:, r] *= -1
                parity += 1
        if parity%2 == 1:
            factors[0] *= -1
            
    return factors


def transform(factors, symm, nonnegative, factors_norm):
    """
    The parameter symm indicates that the objective tensor is symmetric, so the program forces this symmetry over the
    factor matrices.
    The parameter nonnegative indicates that all values of the factor matrices should be nonnegative.
    The parameter factors_norm forces the factor matrices to always have the same prescribed norm, which is the value
    factors_norm.
    
    Parameters
    ----------
    factors : list of 2D arrays
        
    symm : bool

    nonnegative: bool

    factors_norm : float

    Returns
    -------
    factors : list of 2D arrays
    """ 

    L = len(factors)
        
    if symm:
        s = factors[0]
        for l in range(1, L):
            s += factors[l]
        factors[0] = s/L
        for l in range(1, L):
            factors[l] = factors[0]

    if nonnegative:
        for l in range(L):
            factors[l] = np.maximum(factors[l], 0)

    if factors_norm > 0:
        for l in range(L):
            factors[l] = factors_norm * (1/norm(factors[l])) * factors[l]
    
    return factors


@njit(nogil=True)
def vec(M, Bv, num_rows, R):
    """ 
    Take a matrix M with shape (num_rows, R) and stack vertically its columns to form the matrix Bv = vec(M) with shape
    (num_rows*R,).
    """
    
    for r in range(R):
        Bv[r*num_rows:(r+1)*num_rows] = M[:, r]
        
    return Bv


def inflate(T, R, dims):
    """
    Let T be a tensor of shape dims. If rank > dims[l], this function increases T dimensions such that each new
    dimension satisfies new_dims[l] = R. The new entries are all random number very close to zero.
    """

    L = len(dims)
    new_dims = zeros(L, int64)
    slices = []

    for l in range(L):
        slices.append(slice(dims[l]))
        if dims[l] >= R:
            new_dims[l] = dims[l]
        else:
            new_dims[l] = R
            
    new_T = 1e-12*randn(*new_dims)
    new_T[tuple(slices)] = T
    
    return new_T


def deflate(factors, orig_dims, inflate_status):
    """
    If the tensor was inflated, this function restores the factors to their original shape by truncating them.
    """

    if not inflate_status:
        return factors

    else:
        L = len(orig_dims) 
        factors = [ factors[l][:orig_dims[l], :] for l in range(L) ]
        return factors


def sparse_text_rows(filename, width, kind, dims=None):
    """
    Read numerical rows from a sparse tensor text file without buffering the whole file.

    Parameters
    ----------
    filename : str or path-like
        Source text file, with any filename extension.

    width : int
        Expected number of whitespace-separated numbers per nonempty line.

    kind : str
        Either 'data' (floating-point values) or 'idxs' (integer coordinates).

    dims : 1-D integer array or None
        Tensor dimensions used to validate coordinate bounds.

    Returns
    -------
    row : tuple
        Parsed numerical values in one line.
    """

    with open(filename, 'r', encoding='utf-8') as source:
        for lineno, line in enumerate(source, 1):
            fields = line.partition('#')[0].split()
            if not fields:
                continue
            if len(fields) != width:
                raise ValueError('{}:{}: expected {} columns, got {}.'.format(
                    filename, lineno, width, len(fields)))
            try:
                if kind == 'data':
                    row = (float(fields[0]),)
                    if not np.isfinite(row[0]):
                        raise ValueError('non-finite value')
                else:
                    row = tuple(int(field) for field in fields)
                    if any(index < 0 or index >= int(dims[l]) for l, index in enumerate(row)):
                        raise ValueError('coordinate outside tensor dimensions')
            except (ValueError, OverflowError) as exc:
                raise ValueError('{}:{}: invalid {}: {}.'.format(
                    filename, lineno, kind, exc)) from exc
            yield row
            
    return


def load_sparse_file(filename, kind, dims, directory):
    """
    Open a sparse NumPy file by mmap, or convert text rows into a temporary mmap.

    Parameters
    ----------
    filename : str or path-like
        Path to a NumPy .npy file or a whitespace-delimited text file of any extension.

    kind : str
        'data' for one floating-point number per row, 'idxs' for L integer indices.

    dims : 1-D array
        Tensor dimensions used to validate text coordinates.

    directory : str
        Directory used for temporary binary files.

    Returns
    -------
    values : NumPy memmap
        Disk-backed 1-D data values or 2-D coordinate array.
    """

    with open(filename, 'rb') as source:
        is_npy = source.read(6) == b'\x93NUMPY'
    if is_npy:
        return np.load(filename, mmap_mode='r', allow_pickle=False)

    width = 1 if kind == 'data' else len(dims)
    count = sum(1 for _ in sparse_text_rows(filename, width, kind, dims))
    shape = (count,) if kind == 'data' else (count, width)
    dtype = np.float64 if kind == 'data' else np.int64
    path = os.path.join(directory, kind + '.npy')
    values = np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)
    buffer, offset = [], 0
    for row in sparse_text_rows(filename, width, kind, dims):
        buffer.append(row)
        if len(buffer) == 65536:
            end = offset + len(buffer)
            values[offset:end] = np.asarray(buffer, dtype=dtype).reshape((-1,) if kind == 'data' else (-1, width))
            offset = end
            buffer.clear()
    if buffer:
        end = offset + len(buffer)
        values[offset:end] = np.asarray(buffer, dtype=dtype).reshape((-1,) if kind == 'data' else (-1, width))
    values.flush()
    del values
    
    return np.load(path, mmap_mode='r', allow_pickle=False)


def load_sparse_dims(dims):
    """
    Read tensor dimensions from an array or a NumPy/text file.

    Parameters
    ----------
    dims : array-like or str or path-like
        Positive integer dimensions, or a .npy/text file containing them.

    Returns
    -------
    dims : 1-D integer array
        Validated tensor dimensions.
    """

    if isinstance(dims, (str, os.PathLike)):
        with open(dims, 'rb') as source:
            is_npy = source.read(6) == b'\x93NUMPY'
        if is_npy:
            dims = np.load(dims, allow_pickle=False)
        else:
            with open(dims, 'r', encoding='utf-8') as source:
                fields = (line.partition('#')[0].split() for line in source)
                dims = np.asarray([int(field) for line in fields for field in line], dtype=np.int64)
    dims = np.asarray(dims)
    if dims.ndim != 1 or dims.dtype.kind not in 'iu' or not len(dims) or np.any(dims <= 0):
        raise ValueError('dims must contain a 1-D sequence of positive integers.')
    return dims


def load_sparse_files(T, directory):
    """
    Open a sparse tensor in [data, idxs, dims] format without loading its entries into RAM.

    Parameters
    ----------
    T : list [data, idxs, dims]
        data and idxs can each be an existing NumPy array/memmap or a path to a
        NumPy .npy file or a plain text file of ANY extension (.txt, .dat, etc.).
        Text data files contain one finite floating-point value per nonempty line;
        text idxs files contain L zero-based integer indices per line, separated
        by whitespace. Entry i in data corresponds to row i in idxs. Repeated
        coordinates are not supported, and the entries need not be sorted.
        dims may be a small array/list of L positive integers, or a path to
        a .npy file or text file with L whitespace-separated integer dimensions.
        Text inputs are converted internally into temporary .npy memmaps;
        .npy inputs are opened directly with mmap_mode='r'.

    directory : str
        Writable temporary directory for converted text data and indices. Must
        have enough disk space for their binary copies. Temporary files are
        removed by the caller after the decomposition.

    Returns
    -------
    sparse_tensor : list
        [data_memmap, idxs_memmap, dims] ready for out-of-core MLSVD.
    """

    data, idxs, dims = T
    dims = load_sparse_dims(dims)
    if isinstance(data, (str, os.PathLike)):
        data = load_sparse_file(data, 'data', dims, directory)
    if isinstance(idxs, (str, os.PathLike)):
        idxs = load_sparse_file(idxs, 'idxs', dims, directory)
    if data.ndim != 1 or idxs.ndim != 2 or idxs.shape != (len(data), len(dims)):
        raise ValueError('Expected data.shape=(nnz,) and idxs.shape=(nnz, L).')
        
    return [data, idxs, dims]


def coordinate_array_block(block, dims, subtract_one):
    """
    Extract and validate data and indices from one coordinate-value array block.

    Parameters
    ----------
    block : 2-D numeric array
        Rows in the form [i_1, ..., i_L, value].

    dims : 1-D integer array
        Tensor dimensions.

    subtract_one : bool
        Whether input coordinates start at one instead of zero.

    Returns
    -------
    data : 1-D float64 array
        Values in the block.

    idxs : 2-D int64 array
        Validated zero-based coordinates.
    """

    if block.ndim != 2 or block.shape[1] != len(dims) + 1 or block.dtype.kind not in 'iuf':
        raise ValueError('Coordinate-value data must have shape (nnz, L+1) and a numeric dtype.')
    data = np.asarray(block[:, -1], dtype=np.float64)
    coords = block[:, :-1]
    if not np.all(np.isfinite(data)):
        raise ValueError('Sparse tensor values must be finite.')
    if coords.dtype.kind == 'f':
        # Mixed coordinate/value .npy matrices normally use float64. Larger
        # integer indices cannot be represented unambiguously in that format.
        if (not np.all(np.isfinite(coords)) or
                np.any(coords != np.floor(coords)) or
                np.any(np.abs(coords) > 2**53)):
            raise ValueError('Coordinates must be exact, finite integers (at most 2**53 in float arrays).')
    shift = int(subtract_one)
    for l, d in enumerate(dims):
        col = coords[:, l]
        if np.any(col < shift) or np.any(col >= int(d) + shift):
            raise ValueError('Sparse tensor coordinates must be within dims.')
    idxs = np.asarray(coords, dtype=np.int64) - shift
    return data, idxs


def coordinate_text_rows(filename, dims, subtract_one):
    """
    Iterate over coordinate-value text rows without storing the file in RAM.

    Parameters
    ----------
    filename : str or path-like
        Text file of any extension, with L coordinates followed by a value.

    dims : 1-D integer array
        Tensor dimensions.

    subtract_one : bool
        Whether to subtract one from each coordinate.

    Returns
    -------
    entry : tuple
        One floating-point value and a tuple of zero-based integer indices.
    """

    width = len(dims) + 1
    shift = int(subtract_one)
    with open(filename, 'r', encoding='utf-8') as source:
        for lineno, line in enumerate(source, 1):
            fields = line.partition('#')[0].split()
            if not fields:
                continue
            if len(fields) != width:
                raise ValueError('{}:{}: expected {} columns, got {}.'.format(
                    filename, lineno, width, len(fields)))
            try:
                coords = tuple(int(field) - shift for field in fields[:-1])
                value = float(fields[-1])
                if not np.isfinite(value) or any(i < 0 or i >= int(d) for i, d in zip(coords, dims)):
                    raise ValueError('non-finite value or coordinate outside tensor dimensions')
            except (ValueError, OverflowError) as exc:
                raise ValueError('{}:{}: invalid sparse entry: {}.'.format(filename, lineno, exc)) from exc
            yield value, coords


def load_sparse_coordinate_data(T, directory=None, mmap=True):
    """
    Convert a sparse coordinate-value tensor [data, dims, flag] to [data, idxs, dims].

    Parameters
    ----------
    T : list [data, dims, flag]
        data is a 2-D NumPy array of shape (nnz, L+1), or a path to a .npy array of that shape, or a 
        whitespace-delimited text file of any extension. Every row contains i_1 ... i_L value (coordinates first,
        floating-point value last). Blank lines and comments beginning with # are ignored in text files. dims is an 
        array/list of L positive integers, or the path to a text/.npy file containing those dimensions. flag must be a 
        boolean: True subtracts 1 from each input coordinate (one-based indexing); False leaves the zero-based 
        coordinates unchanged. Entries must have unique coordinates, finite values, and valid integer indices. 
        Input NumPy arrays remain in RAM, .npy/text files are processed in fixed-size blocks and converted to 
        disk-backed arrays.

    directory : str or None
        Directory where data.npy, idxs.npy and dims.npy are saved when converting file-backed inputs.
        If the directory does not exist, it is created automatically.

    mmap : bool
        If True, the converted data and idxs arrays are returned as memory-mapped arrays. If False, they are 
        loaded into RAM as ordinary NumPy arrays. This parameter does not affect the conversion or the files 
        saved on disk. Ordinary input arrays always remain in RAM. Default is True.

    Returns
    -------
    sparse_tensor : list
        [data, idxs, dims], with integer zero-based coordinates. For file-backed inputs, data and idxs are 
        either memory-mapped arrays or ordinary NumPy arrays, depending on mmap.
    """

    # Creates folder to save the converted files if necessary.
    if directory is not None:
        os.makedirs(directory, exist_ok=True)

    # Determines how the converted arrays will be loaded.
    mmap_mode = 'r' if mmap else None

    # Validates the indexing convention and tensor dimensions.
    source, dims, subtract_one = T
    if not isinstance(subtract_one, (bool, np.bool_)):
        raise ValueError('The third element of [data, dims, flag] must be a boolean.')
    dims = load_sparse_dims(dims)

    # Identifies the file format independently of its extension.
    if isinstance(source, (str, os.PathLike)):
        with open(source, 'rb') as handle:
            is_npy = handle.read(6) == b'\x93NUMPY'
        if is_npy:
            source = np.load(source, mmap_mode='r', allow_pickle=False)
        else:
            if directory is None:
                raise ValueError('A temporary directory is required for text files.')

            # First pass: validates and counts the tensor entries.
            count = sum(1 for _ in coordinate_text_rows(source, dims, subtract_one))

            if count == 0:
                raise ValueError('The coordinate-value file contains no tensor entries.')

            # Allocates the converted arrays on disk.
            data_path = os.path.join(directory, 'data.npy')
            idxs_path = os.path.join(directory, 'idxs.npy')
            data = np.lib.format.open_memmap(data_path, mode='w+', dtype=np.float64, shape=(count,))
            idxs = np.lib.format.open_memmap(idxs_path, mode='w+', dtype=np.int64, shape=(count, len(dims)))

            # Second pass: separates values and coordinates and writes them in blocks.
            values_buf, coords_buf, offset = [], [], 0
            for value, coords in coordinate_text_rows(source, dims, subtract_one):
                values_buf.append(value)
                coords_buf.append(coords)
                if len(values_buf) == 65536:
                    stop = offset + len(values_buf)
                    data[offset:stop] = values_buf
                    idxs[offset:stop] = coords_buf
                    offset = stop
                    values_buf.clear()
                    coords_buf.clear()

            # Writes the remaining entries.
            if values_buf:
                stop = offset + len(values_buf)
                data[offset:stop] = values_buf
                idxs[offset:stop] = coords_buf

            # Completes the writing of the converted tensor.
            data.flush()
            idxs.flush()
            del data, idxs
            np.save(os.path.join(directory, 'dims.npy'), dims)

            return [np.load(data_path, mmap_mode=mmap_mode), np.load(idxs_path, mmap_mode=mmap_mode), dims]

    # Validates the shape of coordinate-value arrays.
    if not isinstance(source, np.ndarray) or source.ndim != 2 or source.shape[1] != len(dims) + 1:
        raise ValueError('Coordinate-value data must have shape (nnz, L+1).')

    if source.shape[0] == 0:
        raise ValueError('The coordinate-value tensor contains no entries.')

    # Converts ordinary arrays directly in RAM.
    if not isinstance(source, np.memmap):
        data, idxs = coordinate_array_block(source, dims, subtract_one)
        return [data, idxs, dims]

    if directory is None:
        raise ValueError('A temporary directory is required for memory-mapped coordinate-value arrays.')

    # Allocates disk-backed arrays for memory-mapped inputs.
    data_path = os.path.join(directory, 'data.npy')
    idxs_path = os.path.join(directory, 'idxs.npy')
    data = np.lib.format.open_memmap(data_path, mode='w+', dtype=np.float64, shape=(len(source),))
    idxs = np.lib.format.open_memmap(idxs_path, mode='w+', dtype=np.int64, shape=(len(source), len(dims)))

    # Converts memory-mapped inputs without loading the entire tensor into RAM.
    for start in range(0, len(source), OUT_OF_CORE_CHUNK_SIZE):
        stop = min(start + OUT_OF_CORE_CHUNK_SIZE, len(source))
        values, coords = coordinate_array_block(source[start:stop], dims, subtract_one)
        data[start:stop] = values
        idxs[start:stop] = coords

    # Completes the writing of the converted tensor.
    data.flush()
    idxs.flush()
    del data, idxs
    np.save(os.path.join(directory, 'dims.npy'), dims)

    return [np.load(data_path, mmap_mode=mmap_mode), np.load(idxs_path, mmap_mode=mmap_mode), dims]


def sample_sparse_tensor(source_file, output_file, n_lines, seed=42, total_lines=None, threads=None, filter_comments=False, numpy_chunk_size=100_000, one_based=False, int_type=np.int32, save_text=False):
    """
    Samples exactly n_lines approximately equally spaced entries from a sparse tensor, with small random deviations. The 
    source file is read sequentially and may be compressed with GZIP. The sampled entries are saved as memory-mapped 
    NumPy arrays and, optionally, as a text file.

    Parameters
    ----------
    source_file : string or Path
        Path to the original sparse tensor file.

    output_file : string or Path
        Path to the sampled text file. Also determines the names of the NumPy files.

    n_lines : integer
        Number of entries to sample. If equal to total_lines, all entries are selected.

    seed : integer
        Seed for the random number generator.

    total_lines : integer or None
        Number of entries in the original tensor. If None, the entries are counted before sampling.

    threads : integer or None
        Number of threads used for parallel GZIP decompression via rapidgzip.
        If None, all available logical processors are used.

    filter_comments : boolean
        If True, comments and empty lines are ignored.

    numpy_chunk_size : integer
        Number of entries converted to NumPy at a time.

    one_based : boolean
        If True, the original coordinates are assumed to start at 1.
        The NumPy coordinates always start at 0.

    int_type : type
        Integer type used to store the tensor coordinates. Default is np.int32.

    save_text : boolean
        If True, the sampled tensor is also saved as a text file. Otherwise, the selected
        entries are converted directly to NumPy without creating an intermediate text file.
    """

    source_file = Path(source_file).resolve()
    output_file = Path(output_file).resolve()

    data_file = output_file.with_name(output_file.stem + "_data.npy")
    idxs_file = output_file.with_name(output_file.stem + "_idxs.npy")

    if source_file in (output_file, data_file, idxs_file):
        raise ValueError("Input and output files must differ.")

    if not isinstance(n_lines, int) or n_lines <= 0:
        raise ValueError("n_lines must be a positive integer.")

    if not isinstance(numpy_chunk_size, int) or numpy_chunk_size <= 0:
        raise ValueError("numpy_chunk_size must be a positive integer.")

    if not isinstance(one_based, bool):
        raise ValueError("one_based must be a boolean.")

    if threads is None:
        threads = os.cpu_count() or 1

    if not isinstance(threads, int) or threads <= 0:
        raise ValueError("threads must be a positive integer.")

    compressed = source_file.suffix.lower() == ".gz"

    try:
        import rapidgzip
    except ImportError:
        rapidgzip = None

    if total_lines is None:
        print("Counting entries...")

        with open_source(source_file, compressed, rapidgzip, threads) as source:
            total = sum(1 for _ in valid_entries(source, filter_comments))
    else:
        if not isinstance(total_lines, int) or total_lines <= 0:
            raise ValueError("total_lines must be a positive integer.")

        total = total_lines

    if n_lines > total:
        raise ValueError("n_lines exceeds the number of entries.")

    rng = random.Random(seed)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    backend = "rapidgzip" if compressed and rapidgzip is not None else "gzip" if compressed else "binary"

    print(f"Total entries: {total:,}")
    print(f"Entries to select: {n_lines:,}")
    print(f"Backend: {backend}")

    if backend == "rapidgzip":
        print(f"Decompression threads: {threads}")

    t0 = time.time()
    progress_step = max(1, n_lines // 100)

    with open_source(source_file, compressed, rapidgzip, threads) as source:

        entries = selected_entries(source, total, n_lines, rng, filter_comments, progress_step, t0)

        if save_text:
            with open(output_file, "wb", buffering=8 * 1024 * 1024) as output:
                for line in entries:
                    output.write(line)
        else:
            save_sample_numpy(output_file, data_file, idxs_file, n_lines, numpy_chunk_size, one_based, int_type=int_type, entries=entries)

    elapsed = time.time() - t0

    print(f"\nCompleted in {elapsed:.2f} seconds")

    if save_text:
        print(f"Output: {output_file}")
        save_sample_numpy(output_file, data_file, idxs_file, n_lines, numpy_chunk_size, one_based, int_type=int_type)

    return


def selected_entries(source, total, n_lines, rng, filter_comments, progress_step, t0):
    """
    Generates the selected tensor entries sequentially without storing the entire sample in memory.

    Parameters
    ----------
    source : file object
        Source of the tensor entries.

    total : integer
        Total number of entries in the original tensor.

    n_lines : integer
        Number of entries to sample.

    rng : Random
        Random number generator used in the sampling procedure.

    filter_comments : boolean
        If True, comments and empty lines are ignored.

    progress_step : integer
        Number of selected entries between progress updates.

    t0 : float
        Starting time of the sampling procedure.

    Returns
    -------
    line : bytes
        Selected tensor entry, yielded one at a time.
    """

    position = 0
    entries = valid_entries(source, filter_comments)

    for i in range(n_lines):

        if n_lines == total:
            selected_position = i
            line = next(entries, None)
        else:
            selected_position = target(i, total, n_lines, rng)
            gap = selected_position - position
            line = next(islice(entries, gap, None), None)

        if line is None:
            raise ValueError("Source contains fewer entries than total_lines.")

        position = selected_position + 1

        if (i + 1) % progress_step == 0 or i + 1 == n_lines:
            elapsed = time.time() - t0
            progress = 100 * position / total

            print(f"\rProgress: {progress:6.2f}% | Selected: {i + 1:,}/{n_lines:,} | Elapsed: {elapsed:.1f}s", end="", flush=True)

        yield line

    return


@contextmanager
def open_source(source_file, compressed, rapidgzip, threads):
    """
    Open the source file using the appropriate reading or decompression backend.
    """

    if compressed:
        if rapidgzip is not None:
            with open(source_file, "rb") as raw:
                with rapidgzip.open(raw, parallelization=threads) as source:
                    yield source
        else:
            with gzip.open(source_file, "rb") as source:
                yield source
    else:
        with open(source_file, "rb", buffering=8 * 1024 * 1024) as source:
            yield source

    return


def valid_entries(source, filter_comments=False, chunk_size=8 * 1024 * 1024):
    """
    Read entries sequentially in binary chunks, optionally skipping comments and empty lines.
    """

    remainder = b""

    while True:
        chunk = source.read(chunk_size)

        if not chunk:
            break

        parts = (remainder + chunk).split(b"\n")
        remainder = parts.pop()

        for part in parts:
            if filter_comments:
                if not part.strip() or part.lstrip().startswith(b"#"):
                    continue

            yield part + b"\n"

    if remainder:
        if not filter_comments or (remainder.strip() and not remainder.lstrip().startswith(b"#")):
            yield remainder

    return


def target(i, total, n_lines, rng):
    """
    Select a position near the center of the i-th sampling interval with a small random deviation.
    """

    start = i * total // n_lines
    end = (i + 1) * total // n_lines
    center = (start + end - 1) // 2
    deviation = min((end - start) // 10, center - start, end - 1 - center)

    return center + rng.randint(-deviation, deviation)


def save_sample_numpy(output_file, data_file, idxs_file, n_lines, numpy_chunk_size, one_based, int_type=np.int32, entries=None):
    """
    Converts sparse tensor entries to memory-mapped NumPy arrays containing values and coordinates.
    Supports whitespace-separated and comma-separated entries, with the values in the last column.

    Parameters
    ----------
    output_file : string or Path
        Path to the sparse tensor text file. Ignored if entries is not None.

    data_file : string or Path
        Path to the NumPy file containing the tensor values.

    idxs_file : string or Path
        Path to the NumPy file containing the tensor coordinates.

    n_lines : integer
        Number of entries to convert.

    numpy_chunk_size : integer
        Number of entries converted at a time.

    one_based : boolean
        If True, the input coordinates are assumed to start at 1.
        The output coordinates always start at 0.

    int_type : type
        Integer type used to store the tensor coordinates. Default is np.int32.

    entries : iterator or None
        Iterator supplying the tensor entries as binary lines.
        If None, the entries are read directly from output_file.
    """

    print("Converting sample to NumPy...")

    t0 = time.time()

    source_context = (open(output_file, "rb", buffering=8 * 1024 * 1024) if entries is None else nullcontext(entries))

    with source_context as source:

        source = iter(source)
        first_line = next(source, None)

        if first_line is None:
            raise ValueError("No tensor entries found.")

        delimiter = "," if b"," in first_line else None
        L = len(first_line.strip().split(b"," if delimiter == "," else None)) - 1

        if L < 1:
            raise ValueError("Invalid sparse tensor entry.")

        source = chain((first_line,), source)

        dtype = np.dtype([(f"i{l}", int_type) for l in range(L)] + [("value", np.float64)])
        data = np.lib.format.open_memmap(data_file, mode="w+", dtype=np.float64, shape=(n_lines,))
        idxs = np.lib.format.open_memmap(idxs_file, mode="w+", dtype=int_type, shape=(n_lines, L))

        for start in range(0, n_lines, numpy_chunk_size):
            end = min(start + numpy_chunk_size, n_lines)

            lines = list(islice(source, end - start))
            block = np.loadtxt(lines, dtype=dtype, delimiter=delimiter, comments=None, ndmin=1)

            if len(block) != end - start:
                raise ValueError("Invalid or missing tensor entries in the sample.")

            data[start:end] = block["value"]

            for l in range(L):
                idxs[start:end, l] = block[f"i{l}"] - int(one_based)

        data.flush()
        idxs.flush()

        del data, idxs

    print(f"\nNumPy conversion completed in {time.time() - t0:.2f} seconds")
    print(f"Values: {data_file}")
    print(f"Coordinates: {idxs_file}")

    return
