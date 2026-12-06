"""
 Critical Module
 ===============
 This module is responsible for the most costly parts of Tensor Fox.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor as _ThreadPoolExecutor
import numpy as np
import mmap
import psutil
from contextlib import contextmanager, ExitStack
from numpy import dot, empty, zeros, float64, array, linspace, where
from numba import njit, prange, get_num_threads
from scipy.sparse import coo_matrix


@njit(nogil=True, parallel=True)
def fastnorm(A, B):
    m, n = A.shape
    s = 0.0
    if A.flags.f_contiguous and B.flags.f_contiguous:
        for j in prange(n):
            for i in range(m):
                s += (A[i, j] - B[i, j])**2
    else:
        for i in prange(m):
            for j in range(n):
                s += (A[i, j] - B[i, j])**2
    s = np.sqrt(s)
    return s


@njit(nogil=True, parallel=True)
def sparse_fastnorm_computations(data_approx_cols, idxs, factors, R, L, nnz):
    for r in prange(R):
        for i in range(nnz):
            j = idxs[i]
            p = 1
            for l in range(L):
                p *= factors[l][j[l], r]
            data_approx_cols[i, r] += p

    return data_approx_cols


@njit(nogil=True, parallel=True)
def sparse_squared_residual(data, idxs, factors):
    """
    Compute the sum of squared residuals between a sparse tensor and its
    CPD at the coordinates specified by idxs, without explicitly computing
    or storing the approximated tensor entries.
    """
    
    R = factors[0].shape[1]
    L = len(factors)
    nnz = len(data)

    error = 0.0

    for i in prange(nnz):
        j = idxs[i]
        value = 0.0

        for r in range(R):
            p = 1.0
            for l in range(L):
                p *= factors[l][j[l], r]

            value += p

        residual = data[i] - value
        error += residual * residual

    return error


@njit(nogil=True, parallel=True)
def squared_residual(A, B):
    s = 0.0
    for i in prange(A.shape[0]):
        for j in range(A.shape[1]):
            d = A[i, j] - B[i, j]
            s += d*d
    return s


def mean_abs(T, block_size=2**17):
    """
    Computes the mean absolute value of the entries of T without allocating a temporary array with the same size as T.
    The tensor is processed in blocks of approximately 1 MiB for double precision arrays ((2**17)*8 bytes = 1 MiB).
    """

    total = 0.0

    for block in np.nditer(T, flags=['external_loop', 'buffered'], order='K', buffersize=block_size):
        total += np.sum(np.abs(block), dtype=np.float64)

    return total / T.size


@njit(parallel=True)
def sparse_inner_product(data, idxs, factors):
    L = len(factors)
    R = factors[0].shape[1]
    result = 0.0

    for i in prange(len(data)):
        value = 0.0

        for r in range(R):
            p = 1.0
            for l in range(L):
                p *= factors[l][idxs[i, l], r]
            value += p

        result += data[i] * value

    return result


@njit(nogil=True)
def assign_values(init_factors, dims, C, arr, r):
    """
    For each r = 1...R, this function constructs l-th one rank term in the CPD of the initialization tensor. For a third
    order tensor the rank one terms are of the form S[i,j,k]*e_i ⊗ e_j ⊗ e_k for some i,j,k choose through the random
    distribution described in the function smart_sample.
    """
    
    L = len(dims)  
    idx = []
        
    for l in range(L):
        for i in range(dims[l]):
            if (np.sum(arr[l][0: i]) <= C[l][r]) and (C[l][r] < np.sum(arr[l][0: i + 1])):
                init_factors[l][i, r] = 1
                idx.append(i)
                break        

    return init_factors, idx


@njit(inline='always')
def _key(bits, i):
    m = bits.flat[i] & np.uint64(0x7fffffffffffffff)
    if m > np.uint64(0x7ff0000000000000):
        return np.uint64(0x7fffffffffffffff)
    return np.uint64(0x7ff0000000000000) - m


@njit(inline='always')
def _less(bits, i, j):
    a, b = _key(bits, i), _key(bits, j)
    return a < b or (a == b and i < j)


@njit(nogil=True)
def _insertion(bits, idx, lo, hi):
    for i in range(lo+1, hi):
        x = idx[i]
        k = _key(bits, x)
        j = i
        while j > lo:
            y = idx[j-1]
            q = _key(bits, y)
            if q < k or (q == k and y < x):
                break
            idx[j] = y
            j -= 1
        idx[j] = x


@njit(nogil=True)
def _sift(bits, idx, lo, root, n):
    x = idx[lo+root]
    while 2*root+1 < n:
        c = 2*root+1
        if c+1 < n and _less(bits, idx[lo+c], idx[lo+c+1]):
            c += 1
        if not _less(bits, x, idx[lo+c]):
            break
        idx[lo+root] = idx[lo+c]
        root = c
    idx[lo+root] = x


@njit(nogil=True)
def _heap_sort(bits, idx, lo, hi):
    n = hi-lo
    for root in range(n//2-1, -1, -1):
        _sift(bits, idx, lo, root, n)
    for end in range(n-1, 0, -1):
        tmp = idx[lo]
        idx[lo] = idx[lo+end]
        idx[lo+end] = tmp
        _sift(bits, idx, lo, 0, end)


@njit(nogil=True)
def _intro(bits, idx, lo, hi, depth):
    while hi-lo > 24:
        if depth == 0:
            _heap_sort(bits, idx, lo, hi)
            return
        depth -= 1
        a, b, c = idx[lo], idx[lo+(hi-lo)//2], idx[hi-1]
        if _less(bits, b, a):
            a, b = b, a
        if _less(bits, c, b):
            b, c = c, b
        if _less(bits, b, a):
            b = a
        p, kp = b, _key(bits, b)
        i, j = lo, hi-1
        while i <= j:
            while i < hi:
                x = idx[i]
                k = _key(bits, x)
                if not (k < kp or (k == kp and x < p)):
                    break
                i += 1
            while j >= lo:
                x = idx[j]
                k = _key(bits, x)
                if not (k > kp or (k == kp and x > p)):
                    break
                j -= 1
            if i <= j:
                tmp = idx[i]
                idx[i] = idx[j]
                idx[j] = tmp
                i += 1
                j -= 1
        if j+1-lo < hi-i:
            if lo < j+1:
                _intro(bits, idx, lo, j+1, depth)
            lo = i
        else:
            if i < hi:
                _intro(bits, idx, i, hi, depth)
            hi = j+1
    _insertion(bits, idx, lo, hi)


@njit(nogil=True)
def _introsort(bits, idx, lo, hi):
    n = hi-lo
    depth = 0
    while n > 1:
        n //= 2
        depth += 2
    _intro(bits, idx, lo, hi, depth)


@njit(inline='always')
def _digit(bits, i, shift):
    if shift >= 0:
        return np.int64((_key(bits, i) >> np.uint64(shift)) & np.uint64(255))
    return np.int64((np.uint64(i) >> np.uint64(shift+64)) & np.uint64(255))


@njit(nogil=True)
def _flag(bits, idx, lo, hi, shift, level, counts, starts, cursors, ends):
    if hi-lo <= 32:
        _insertion(bits, idx, lo, hi)
        return
    if shift < -64:
        return
    for b in range(256):
        counts[level, b] = 0
    for p in range(lo, hi):
        counts[level, _digit(bits, idx[p], shift)] += 1
    p = lo
    nonempty = 0
    for b in range(256):
        starts[level, b] = p
        cursors[level, b] = p
        p += counts[level, b]
        ends[level, b] = p
        if counts[level, b] != 0:
            nonempty += 1
    if nonempty > 1:
        for b in range(256):
            while cursors[level, b] < ends[level, b]:
                p = cursors[level, b]
                x = idx[p]
                d = _digit(bits, x, shift)
                if d == b:
                    cursors[level, b] += 1
                else:
                    q = cursors[level, d]
                    idx[p] = idx[q]
                    idx[q] = x
                    cursors[level, d] += 1
    for b in range(256):
        a, z = starts[level, b], ends[level, b]
        if z-a > 1:
            next_shift = shift-8
            if next_shift == -8 and idx.itemsize == 4:
                next_shift = -40
            if shift == 0:
                ordered = True
                for p in range(a+1, z):
                    if idx[p-1] > idx[p]:
                        ordered = False
                        break
                if ordered:
                    continue
            _flag(bits, idx, a, z, next_shift, level+1, counts, starts, cursors, ends)


@njit(nogil=True)
def _first_pass(bits, idx):
    edges = np.zeros(65537, np.int64)
    for i in range(bits.size):
        b = np.int64(_key(bits, i) >> np.uint64(48))
        edges[b+1] += 1
    for b in range(65536):
        edges[b+1] += edges[b]
    cursor = edges[:-1].copy()
    for i in range(bits.size):
        b = np.int64(_key(bits, i) >> np.uint64(48))
        idx[cursor[b]] = i
        cursor[b] += 1
    return edges


@njit(nogil=True, parallel=True)
def _sort_buckets(bits, idx, edges, jobs, method, workers):
    for worker in prange(workers):
        counts = np.empty((15, 256), np.int64)
        starts = np.empty_like(counts)
        cursors = np.empty_like(counts)
        ends = np.empty_like(counts)
        for j in range(worker, jobs.size, workers):
            b = jobs[j]
            a, z = edges[b], edges[b+1]
            if method == 0:
                _introsort(bits, idx, a, z)
            else:
                _flag(bits, idx, a, z, 40, 0, counts, starts, cursors, ends)
    
    
@njit(nogil=True, parallel=True)
def unfold1_order3(T, Tl, dims):
    I0, I1, I2 = dims
    for i2 in prange(I2):
        for i1 in range(I1):
            s = i2*I1 + i1
            Tl[:,s] = T[:, i1, i2]
    return Tl


@njit(nogil=True, parallel=True)
def unfold2_order3(T, Tl, dims):
    I0, I1, I2 = dims
    for i2 in prange(I2):
        for i0 in range(I0):
            s = i2*I0 + i0
            Tl[:,s] = T[i0, :, i2]
    return Tl


@njit(nogil=True, parallel=True)
def unfold3_order3(T, Tl, dims):
    I0, I1, I2 = dims
    for i1 in prange(I1):
        for i0 in range(I0):
            s = i1*I0 + i0
            Tl[:,s] = T[i0, i1, :]
    return Tl


@njit(nogil=True, parallel=True)
def unfold1_order4(T, Tl, dims):
    I0, I1, I2, I3 = dims
    for i3 in prange(I3):
        for i2 in range(I2):
            for i1 in range(I1):
                s = i3*I1*I2 + i2*I1 + i1
                Tl[:,s] = T[:, i1, i2, i3]
    return Tl


@njit(nogil=True, parallel=True)
def unfold2_order4(T, Tl, dims):
    I0, I1, I2, I3 = dims
    for i3 in prange(I3):
        for i2 in range(I2):
            for i0 in range(I0):
                s = i3*I0*I2 + i2*I0 + i0
                Tl[:,s] = T[i0, :, i2, i3]
    return Tl


@njit(nogil=True, parallel=True)
def unfold3_order4(T, Tl, dims):
    I0, I1, I2, I3 = dims
    for i3 in prange(I3):
        for i1 in range(I1):
            for i0 in range(I0):
                s = i3*I0*I1 + i1*I0 + i0
                Tl[:,s] = T[i0, i1, :, i3]
    return Tl


@njit(nogil=True, parallel=True)
def unfold4_order4(T, Tl, dims):
    I0, I1, I2, I3 = dims
    for i2 in prange(I2):
        for i1 in range(I1):
            for i0 in range(I0):
                s = i2*I0*I1 + i1*I0 + i0
                Tl[:,s] = T[i0, i1, i2, :]
    return Tl


@njit(nogil=True, parallel=True)
def unfold1_order5(T, Tl, dims):
    I0, I1, I2, I3, I4 = dims
    for i4 in prange(I4):
        for i3 in range(I3):
            for i2 in range(I2):
                for i1 in range(I1):
                    s = i4*I1*I2*I3 + i3*I1*I2 + i2*I1 + i1
                    Tl[:,s] = T[:, i1, i2, i3, i4]
    return Tl


@njit(nogil=True, parallel=True)
def unfold2_order5(T, Tl, dims):
    I0, I1, I2, I3, I4 = dims
    for i4 in prange(I4):
        for i3 in range(I3):
            for i2 in range(I2):
                for i0 in range(I0):
                    s = i4*I0*I2*I3 + i3*I0*I2 + i2*I0 + i0
                    Tl[:,s] = T[i0, :, i2, i3, i4]
    return Tl


@njit(nogil=True, parallel=True)
def unfold3_order5(T, Tl, dims):
    I0, I1, I2, I3, I4 = dims
    for i4 in prange(I4):
        for i3 in range(I3):
            for i1 in range(I1):
                for i0 in range(I0):
                    s = i4*I0*I1*I3 + i3*I0*I1 + i1*I0 + i0
                    Tl[:,s] = T[i0, i1, :, i3, i4]
    return Tl


@njit(nogil=True, parallel=True)
def unfold4_order5(T, Tl, dims):
    I0, I1, I2, I3, I4 = dims
    for i4 in prange(I4):
        for i2 in range(I2):
            for i1 in range(I1):
                for i0 in range(I0):
                    s = i4*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                    Tl[:,s] = T[i0, i1, i2, :, i4]
    return Tl


@njit(nogil=True, parallel=True)
def unfold5_order5(T, Tl, dims):
    I0, I1, I2, I3, I4 = dims
    for i3 in prange(I3):
        for i2 in range(I2):
            for i1 in range(I1):
                for i0 in range(I0):
                    s = i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                    Tl[:,s] = T[i0, i1, i2, i3, :]
    return Tl


@njit(nogil=True, parallel=True)
def unfold1_order6(T, Tl, dims):
    I0, I1, I2, I3, I4, I5 = dims
    for i5 in prange(I5):
        for i4 in range(I4):
            for i3 in range(I3):
                for i2 in range(I2):
                    for i1 in range(I1):
                        s = i5*I1*I2*I3*I4 + i4*I1*I2*I3 + i3*I1*I2 + i2*I1 + i1
                        Tl[:,s] = T[:, i1, i2, i3, i4, i5]
    return Tl


@njit(nogil=True, parallel=True)
def unfold2_order6(T, Tl, dims):
    I0, I1, I2, I3, I4, I5 = dims
    for i5 in prange(I5):
        for i4 in range(I4):
            for i3 in range(I3):
                for i2 in range(I2):
                    for i0 in range(I0):
                        s = i5*I0*I2*I3*I4 + i4*I0*I2*I3 + i3*I0*I2 + i2*I0 + i0
                        Tl[:,s] = T[i0, :, i2, i3, i4, i5]
    return Tl


@njit(nogil=True, parallel=True)
def unfold3_order6(T, Tl, dims):
    I0, I1, I2, I3, I4, I5 = dims
    for i5 in prange(I5):
        for i4 in range(I4):
            for i3 in range(I3):
                for i1 in range(I1):
                    for i0 in range(I0):
                        s = i5*I0*I1*I3*I4 + i4*I0*I1*I3 + i3*I0*I1 + i1*I0 + i0
                        Tl[:,s] = T[i0, i1, :, i3, i4, i5]
    return Tl


@njit(nogil=True, parallel=True)
def unfold4_order6(T, Tl, dims):
    I0, I1, I2, I3, I4, I5 = dims
    for i5 in prange(I5):
        for i4 in range(I4):
            for i2 in range(I2):
                for i1 in range(I1):
                    for i0 in range(I0):
                        s = i5*I0*I1*I2*I4 + i4*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                        Tl[:,s] = T[i0, i1, i2, :, i4, i5]
    return Tl


@njit(nogil=True, parallel=True)
def unfold5_order6(T, Tl, dims):
    I0, I1, I2, I3, I4, I5 = dims
    for i5 in prange(I5):
        for i3 in range(I3):
            for i2 in range(I2):
                for i1 in range(I1):
                    for i0 in range(I0):
                        s = i5*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                        Tl[:,s] = T[i0, i1, i2, i3, :, i5]
    return Tl


@njit(nogil=True, parallel=True)
def unfold6_order6(T, Tl, dims):
    I0, I1, I2, I3, I4, I5 = dims
    for i4 in prange(I4):
        for i3 in range(I3):
            for i2 in range(I2):
                for i1 in range(I1):
                    for i0 in range(I0):
                        s = i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                        Tl[:,s] = T[i0, i1, i2, i3, i4, :]
    return Tl


@njit(nogil=True, parallel=True)
def unfold1_order7(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6 = dims
    for i6 in prange(I6):
        for i5 in range(I5):
            for i4 in range(I4):
                for i3 in range(I3):
                    for i2 in range(I2):
                        for i1 in range(I1):
                            s = i6*I1*I2*I3*I4*I5 + i5*I1*I2*I3*I4 + i4*I1*I2*I3 + i3*I1*I2 + i2*I1 + i1
                            Tl[:,s] = T[:, i1, i2, i3, i4, i5, i6]
    return Tl


@njit(nogil=True, parallel=True)
def unfold2_order7(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6 = dims
    for i6 in prange(I6):
        for i5 in range(I5):
            for i4 in range(I4):
                for i3 in range(I3):
                    for i2 in range(I2):
                        for i0 in range(I0):
                            s = i6*I0*I2*I3*I4*I5 + i5*I0*I2*I3*I4 + i4*I0*I2*I3 + i3*I0*I2 + i2*I0 + i0
                            Tl[:,s] = T[i0, :, i2, i3, i4, i5, i6]
    return Tl


@njit(nogil=True, parallel=True)
def unfold3_order7(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6 = dims
    for i6 in prange(I6):
        for i5 in range(I5):
            for i4 in range(I4):
                for i3 in range(I3):
                    for i1 in range(I1):
                        for i0 in range(I0):
                            s = i6*I0*I1*I3*I4*I5 + i5*I0*I1*I3*I4 + i4*I0*I1*I3 + i3*I0*I1 + i1*I0 + i0
                            Tl[:,s] = T[i0, i1, :, i3, i4, i5, i6]
    return Tl


@njit(nogil=True, parallel=True)
def unfold4_order7(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6 = dims
    for i6 in prange(I6):
        for i5 in range(I5):
            for i4 in range(I4):
                for i2 in range(I2):
                    for i1 in range(I1):
                        for i0 in range(I0):
                            s = i6*I0*I1*I2*I4*I5 + i5*I0*I1*I2*I4 + i4*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                            Tl[:,s] = T[i0, i1, i2, :, i4, i5, i6]
    return Tl


@njit(nogil=True, parallel=True)
def unfold5_order7(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6 = dims
    for i6 in prange(I6):
        for i5 in range(I5):
            for i3 in range(I3):
                for i2 in range(I2):
                    for i1 in range(I1):
                        for i0 in range(I0):
                            s = i6*I0*I1*I2*I3*I5 + i5*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                            Tl[:,s] = T[i0, i1, i2, i3, :, i5, i6]
    return Tl


@njit(nogil=True, parallel=True)
def unfold6_order7(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6 = dims
    for i6 in prange(I6):
        for i4 in range(I4):
            for i3 in range(I3):
                for i2 in range(I2):
                    for i1 in range(I1):
                        for i0 in range(I0):
                            s = i6*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                            Tl[:,s] = T[i0, i1, i2, i3, i4, :, i6]
    return Tl


@njit(nogil=True, parallel=True)
def unfold7_order7(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6 = dims
    for i5 in prange(I5):
        for i4 in range(I4):
            for i3 in range(I3):
                for i2 in range(I2):
                    for i1 in range(I1):
                        for i0 in range(I0):
                            s = i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                            Tl[:,s] = T[i0, i1, i2, i3, i4, i5, :]
    return Tl


@njit(nogil=True, parallel=True)
def unfold1_order8(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7 = dims
    for i7 in prange(I7):
        for i6 in range(I6):
            for i5 in range(I5):
                for i4 in range(I4):
                    for i3 in range(I3):
                        for i2 in range(I2):
                            for i1 in range(I1):
                                s = i7*I1*I2*I3*I4*I5*I6 + i6*I1*I2*I3*I4*I5 + i5*I1*I2*I3*I4 + i4*I1*I2*I3 + i3*I1*I2 + i2*I1 + i1
                                Tl[:,s] = T[:, i1, i2, i3, i4, i5, i6, i7]
    return Tl


@njit(nogil=True, parallel=True)
def unfold2_order8(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7 = dims
    for i7 in prange(I7):
        for i6 in range(I6):
            for i5 in range(I5):
                for i4 in range(I4):
                    for i3 in range(I3):
                        for i2 in range(I2):
                            for i0 in range(I0):
                                s = i7*I0*I2*I3*I4*I5*I6 + i6*I0*I2*I3*I4*I5 + i5*I0*I2*I3*I4 + i4*I0*I2*I3 + i3*I0*I2 + i2*I0 + i0
                                Tl[:,s] = T[i0, :, i2, i3, i4, i5, i6, i7]
    return Tl


@njit(nogil=True, parallel=True)
def unfold3_order8(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7 = dims
    for i7 in prange(I7):
        for i6 in range(I6):
            for i5 in range(I5):
                for i4 in range(I4):
                    for i3 in range(I3):
                        for i1 in range(I1):
                            for i0 in range(I0):
                                s = i7*I0*I1*I3*I4*I5*I6 + i6*I0*I1*I3*I4*I5 + i5*I0*I1*I3*I4 + i4*I0*I1*I3 + i3*I0*I1 + i1*I0 + i0
                                Tl[:,s] = T[i0, i1, :, i3, i4, i5, i6, i7]
    return Tl


@njit(nogil=True, parallel=True)
def unfold4_order8(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7 = dims
    for i7 in prange(I7):
        for i6 in range(I6):
            for i5 in range(I5):
                for i4 in range(I4):
                    for i2 in range(I2):
                        for i1 in range(I1):
                            for i0 in range(I0):
                                s = i7*I0*I1*I2*I4*I5*I6 + i6*I0*I1*I2*I4*I5 + i5*I0*I1*I2*I4 + i4*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                Tl[:,s] = T[i0, i1, i2, :, i4, i5, i6, i7]
    return Tl


@njit(nogil=True, parallel=True)
def unfold5_order8(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7 = dims
    for i7 in prange(I7):
        for i6 in range(I6):
            for i5 in range(I5):
                for i3 in range(I3):
                    for i2 in range(I2):
                        for i1 in range(I1):
                            for i0 in range(I0):
                                s = i7*I0*I1*I2*I3*I5*I6 + i6*I0*I1*I2*I3*I5 + i5*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                Tl[:,s] = T[i0, i1, i2, i3, :, i5, i6, i7]
    return Tl


@njit(nogil=True, parallel=True)
def unfold6_order8(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7 = dims
    for i7 in prange(I7):
        for i6 in range(I6):
            for i4 in range(I4):
                for i3 in range(I3):
                    for i2 in range(I2):
                        for i1 in range(I1):
                            for i0 in range(I0):
                                s = i7*I0*I1*I2*I3*I4*I6 + i6*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                Tl[:,s] = T[i0, i1, i2, i3, i4, :, i6, i7]
    return Tl


@njit(nogil=True, parallel=True)
def unfold7_order8(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7 = dims
    for i7 in prange(I7):
        for i5 in range(I5):
            for i4 in range(I4):
                for i3 in range(I3):
                    for i2 in range(I2):
                        for i1 in range(I1):
                            for i0 in range(I0):
                                s = i7*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                Tl[:,s] = T[i0, i1, i2, i3, i4, i5, :, i7]
    return Tl


@njit(nogil=True, parallel=True)
def unfold8_order8(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7 = dims
    for i6 in prange(I6):
        for i5 in range(I5):
            for i4 in range(I4):
                for i3 in range(I3):
                    for i2 in range(I2):
                        for i1 in range(I1):
                            for i0 in range(I0):
                                s = i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, :]
    return Tl


@njit(nogil=True, parallel=True)
def unfold1_order9(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8 = dims
    for i8 in prange(I8):
        for i7 in range(I7):
            for i6 in range(I6):
                for i5 in range(I5):
                    for i4 in range(I4):
                        for i3 in range(I3):
                            for i2 in range(I2):
                                for i1 in range(I1):
                                    s = i8*I1*I2*I3*I4*I5*I6*I7 + i7*I1*I2*I3*I4*I5*I6 + i6*I1*I2*I3*I4*I5 + i5*I1*I2*I3*I4 + i4*I1*I2*I3 + i3*I1*I2 + i2*I1 + i1
                                    Tl[:,s] = T[:, i1, i2, i3, i4, i5, i6, i7, i8]
    return Tl


@njit(nogil=True, parallel=True)
def unfold2_order9(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8 = dims
    for i8 in prange(I8):
        for i7 in range(I7):
            for i6 in range(I6):
                for i5 in range(I5):
                    for i4 in range(I4):
                        for i3 in range(I3):
                            for i2 in range(I2):
                                for i0 in range(I0):
                                    s = i8*I0*I2*I3*I4*I5*I6*I7 + i7*I0*I2*I3*I4*I5*I6 + i6*I0*I2*I3*I4*I5 + i5*I0*I2*I3*I4 + i4*I0*I2*I3 + i3*I0*I2 + i2*I0 + i0
                                    Tl[:,s] = T[i0, :, i2, i3, i4, i5, i6, i7, i8]
    return Tl


@njit(nogil=True, parallel=True)
def unfold3_order9(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8 = dims
    for i8 in prange(I8):
        for i7 in range(I7):
            for i6 in range(I6):
                for i5 in range(I5):
                    for i4 in range(I4):
                        for i3 in range(I3):
                            for i1 in range(I1):
                                for i0 in range(I0):
                                    s = i8*I0*I1*I3*I4*I5*I6*I7 + i7*I0*I1*I3*I4*I5*I6 + i6*I0*I1*I3*I4*I5 + i5*I0*I1*I3*I4 + i4*I0*I1*I3 + i3*I0*I1 + i1*I0 + i0
                                    Tl[:,s] = T[i0, i1, :, i3, i4, i5, i6, i7, i8]
    return Tl


@njit(nogil=True, parallel=True)
def unfold4_order9(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8 = dims
    for i8 in prange(I8):
        for i7 in range(I7):
            for i6 in range(I6):
                for i5 in range(I5):
                    for i4 in range(I4):
                        for i2 in range(I2):
                            for i1 in range(I1):
                                for i0 in range(I0):
                                    s = i8*I0*I1*I2*I4*I5*I6*I7 + i7*I0*I1*I2*I4*I5*I6 + i6*I0*I1*I2*I4*I5 + i5*I0*I1*I2*I4 + i4*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                    Tl[:,s] = T[i0, i1, i2, :, i4, i5, i6, i7, i8]
    return Tl


@njit(nogil=True, parallel=True)
def unfold5_order9(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8 = dims
    for i8 in prange(I8):
        for i7 in range(I7):
            for i6 in range(I6):
                for i5 in range(I5):
                    for i3 in range(I3):
                        for i2 in range(I2):
                            for i1 in range(I1):
                                for i0 in range(I0):
                                    s = i8*I0*I1*I2*I3*I5*I6*I7 + i7*I0*I1*I2*I3*I5*I6 + i6*I0*I1*I2*I3*I5 + i5*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                    Tl[:,s] = T[i0, i1, i2, i3, :, i5, i6, i7, i8]
    return Tl


@njit(nogil=True, parallel=True)
def unfold6_order9(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8 = dims
    for i8 in prange(I8):
        for i7 in range(I7):
            for i6 in range(I6):
                for i4 in range(I4):
                    for i3 in range(I3):
                        for i2 in range(I2):
                            for i1 in range(I1):
                                for i0 in range(I0):
                                    s = i8*I0*I1*I2*I3*I4*I6*I7 + i7*I0*I1*I2*I3*I4*I6 + i6*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                    Tl[:,s] = T[i0, i1, i2, i3, i4, :, i6, i7, i8]
    return Tl


@njit(nogil=True, parallel=True)
def unfold7_order9(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8 = dims
    for i8 in prange(I8):
        for i7 in range(I7):
            for i5 in range(I5):
                for i4 in range(I4):
                    for i3 in range(I3):
                        for i2 in range(I2):
                            for i1 in range(I1):
                                for i0 in range(I0):
                                    s = i8*I0*I1*I2*I3*I4*I5*I7 + i7*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                    Tl[:,s] = T[i0, i1, i2, i3, i4, i5, :, i7, i8]
    return Tl


@njit(nogil=True, parallel=True)
def unfold8_order9(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8 = dims
    for i8 in prange(I8):
        for i6 in range(I6):
            for i5 in range(I5):
                for i4 in range(I4):
                    for i3 in range(I3):
                        for i2 in range(I2):
                            for i1 in range(I1):
                                for i0 in range(I0):
                                    s = i8*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                    Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, :, i8]
    return Tl


@njit(nogil=True, parallel=True)
def unfold9_order9(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8 = dims
    for i7 in prange(I7):
        for i6 in range(I6):
            for i5 in range(I5):
                for i4 in range(I4):
                    for i3 in range(I3):
                        for i2 in range(I2):
                            for i1 in range(I1):
                                for i0 in range(I0):
                                    s = i7*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                    Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, i7, :]
    return Tl


@njit(nogil=True, parallel=True)
def unfold1_order10(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9 = dims
    for i9 in prange(I9):
        for i8 in range(I8):
            for i7 in range(I7):
                for i6 in range(I6):
                    for i5 in range(I5):
                        for i4 in range(I4):
                            for i3 in range(I3):
                                for i2 in range(I2):
                                    for i1 in range(I1):
                                        s = i9*I1*I2*I3*I4*I5*I6*I7*I8 + i8*I1*I2*I3*I4*I5*I6*I7 + i7*I1*I2*I3*I4*I5*I6 + i6*I1*I2*I3*I4*I5 + i5*I1*I2*I3*I4 + i4*I1*I2*I3 + i3*I1*I2 + i2*I1 + i1
                                        Tl[:,s] = T[:, i1, i2, i3, i4, i5, i6, i7, i8, i9]
    return Tl


@njit(nogil=True, parallel=True)
def unfold2_order10(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9 = dims
    for i9 in prange(I9):
        for i8 in range(I8):
            for i7 in range(I7):
                for i6 in range(I6):
                    for i5 in range(I5):
                        for i4 in range(I4):
                            for i3 in range(I3):
                                for i2 in range(I2):
                                    for i0 in range(I0):
                                        s = i9*I0*I2*I3*I4*I5*I6*I7*I8 + i8*I0*I2*I3*I4*I5*I6*I7 + i7*I0*I2*I3*I4*I5*I6 + i6*I0*I2*I3*I4*I5 + i5*I0*I2*I3*I4 + i4*I0*I2*I3 + i3*I0*I2 + i2*I0 + i0
                                        Tl[:,s] = T[i0, :, i2, i3, i4, i5, i6, i7, i8, i9]
    return Tl


@njit(nogil=True, parallel=True)
def unfold3_order10(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9 = dims
    for i9 in prange(I9):
        for i8 in range(I8):
            for i7 in range(I7):
                for i6 in range(I6):
                    for i5 in range(I5):
                        for i4 in range(I4):
                            for i3 in range(I3):
                                for i1 in range(I1):
                                    for i0 in range(I0):
                                        s = i9*I0*I1*I3*I4*I5*I6*I7*I8 + i8*I0*I1*I3*I4*I5*I6*I7 + i7*I0*I1*I3*I4*I5*I6 + i6*I0*I1*I3*I4*I5 + i5*I0*I1*I3*I4 + i4*I0*I1*I3 + i3*I0*I1 + i1*I0 + i0
                                        Tl[:,s] = T[i0, i1, :, i3, i4, i5, i6, i7, i8, i9]
    return Tl


@njit(nogil=True, parallel=True)
def unfold4_order10(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9 = dims
    for i9 in prange(I9):
        for i8 in range(I8):
            for i7 in range(I7):
                for i6 in range(I6):
                    for i5 in range(I5):
                        for i4 in range(I4):
                            for i2 in range(I2):
                                for i1 in range(I1):
                                    for i0 in range(I0):
                                        s = i9*I0*I1*I2*I4*I5*I6*I7*I8 + i8*I0*I1*I2*I4*I5*I6*I7 + i7*I0*I1*I2*I4*I5*I6 + i6*I0*I1*I2*I4*I5 + i5*I0*I1*I2*I4 + i4*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                        Tl[:,s] = T[i0, i1, i2, :, i4, i5, i6, i7, i8, i9]
    return Tl


@njit(nogil=True, parallel=True)
def unfold5_order10(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9 = dims
    for i9 in prange(I9):
        for i8 in range(I8):
            for i7 in range(I7):
                for i6 in range(I6):
                    for i5 in range(I5):
                        for i3 in range(I3):
                            for i2 in range(I2):
                                for i1 in range(I1):
                                    for i0 in range(I0):
                                        s = i9*I0*I1*I2*I3*I5*I6*I7*I8 + i8*I0*I1*I2*I3*I5*I6*I7 + i7*I0*I1*I2*I3*I5*I6 + i6*I0*I1*I2*I3*I5 + i5*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                        Tl[:,s] = T[i0, i1, i2, i3, :, i5, i6, i7, i8, i9]
    return Tl


@njit(nogil=True, parallel=True)
def unfold6_order10(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9 = dims
    for i9 in prange(I9):
        for i8 in range(I8):
            for i7 in range(I7):
                for i6 in range(I6):
                    for i4 in range(I4):
                        for i3 in range(I3):
                            for i2 in range(I2):
                                for i1 in range(I1):
                                    for i0 in range(I0):
                                        s = i9*I0*I1*I2*I3*I4*I6*I7*I8 + i8*I0*I1*I2*I3*I4*I6*I7 + i7*I0*I1*I2*I3*I4*I6 + i6*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                        Tl[:,s] = T[i0, i1, i2, i3, i4, :, i6, i7, i8, i9]
    return Tl


@njit(nogil=True, parallel=True)
def unfold7_order10(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9 = dims
    for i9 in prange(I9):
        for i8 in range(I8):
            for i7 in range(I7):
                for i5 in range(I5):
                    for i4 in range(I4):
                        for i3 in range(I3):
                            for i2 in range(I2):
                                for i1 in range(I1):
                                    for i0 in range(I0):
                                        s = i9*I0*I1*I2*I3*I4*I5*I7*I8 + i8*I0*I1*I2*I3*I4*I5*I7 + i7*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                        Tl[:,s] = T[i0, i1, i2, i3, i4, i5, :, i7, i8, i9]
    return Tl


@njit(nogil=True, parallel=True)
def unfold8_order10(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9 = dims
    for i9 in prange(I9):
        for i8 in range(I8):
            for i6 in range(I6):
                for i5 in range(I5):
                    for i4 in range(I4):
                        for i3 in range(I3):
                            for i2 in range(I2):
                                for i1 in range(I1):
                                    for i0 in range(I0):
                                        s = i9*I0*I1*I2*I3*I4*I5*I6*I8 + i8*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                        Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, :, i8, i9]
    return Tl


@njit(nogil=True, parallel=True)
def unfold9_order10(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9 = dims
    for i9 in prange(I9):
        for i7 in range(I7):
            for i6 in range(I6):
                for i5 in range(I5):
                    for i4 in range(I4):
                        for i3 in range(I3):
                            for i2 in range(I2):
                                for i1 in range(I1):
                                    for i0 in range(I0):
                                        s = i9*I0*I1*I2*I3*I4*I5*I6*I7 + i7*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                        Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, i7, :, i9]
    return Tl


@njit(nogil=True, parallel=True)
def unfold10_order10(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9 = dims
    for i8 in prange(I8):
        for i7 in range(I7):
            for i6 in range(I6):
                for i5 in range(I5):
                    for i4 in range(I4):
                        for i3 in range(I3):
                            for i2 in range(I2):
                                for i1 in range(I1):
                                    for i0 in range(I0):
                                        s = i8*I0*I1*I2*I3*I4*I5*I6*I7 + i7*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                        Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, i7, i8, :]
    return Tl


@njit(nogil=True, parallel=True)
def unfold1_order11(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10 = dims
    for i10 in prange(I10):
        for i9 in range(I9):
            for i8 in range(I8):
                for i7 in range(I7):
                    for i6 in range(I6):
                        for i5 in range(I5):
                            for i4 in range(I4):
                                for i3 in range(I3):
                                    for i2 in range(I2):
                                        for i1 in range(I1):
                                            s = i10*I1*I2*I3*I4*I5*I6*I7*I8*I9 + i9*I1*I2*I3*I4*I5*I6*I7*I8 + i8*I1*I2*I3*I4*I5*I6*I7 + i7*I1*I2*I3*I4*I5*I6 + i6*I1*I2*I3*I4*I5 + i5*I1*I2*I3*I4 + i4*I1*I2*I3 + i3*I1*I2 + i2*I1 + i1
                                            Tl[:,s] = T[:, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10]
    return Tl


@njit(nogil=True, parallel=True)
def unfold2_order11(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10 = dims
    for i10 in prange(I10):
        for i9 in range(I9):
            for i8 in range(I8):
                for i7 in range(I7):
                    for i6 in range(I6):
                        for i5 in range(I5):
                            for i4 in range(I4):
                                for i3 in range(I3):
                                    for i2 in range(I2):
                                        for i0 in range(I0):
                                            s = i10*I0*I2*I3*I4*I5*I6*I7*I8*I9 + i9*I0*I2*I3*I4*I5*I6*I7*I8 + i8*I0*I2*I3*I4*I5*I6*I7 + i7*I0*I2*I3*I4*I5*I6 + i6*I0*I2*I3*I4*I5 + i5*I0*I2*I3*I4 + i4*I0*I2*I3 + i3*I0*I2 + i2*I0 + i0
                                            Tl[:,s] = T[i0, :, i2, i3, i4, i5, i6, i7, i8, i9, i10]
    return Tl


@njit(nogil=True, parallel=True)
def unfold3_order11(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10 = dims
    for i10 in prange(I10):
        for i9 in range(I9):
            for i8 in range(I8):
                for i7 in range(I7):
                    for i6 in range(I6):
                        for i5 in range(I5):
                            for i4 in range(I4):
                                for i3 in range(I3):
                                    for i1 in range(I1):
                                        for i0 in range(I0):
                                            s = i10*I0*I1*I3*I4*I5*I6*I7*I8*I9 + i9*I0*I1*I3*I4*I5*I6*I7*I8 + i8*I0*I1*I3*I4*I5*I6*I7 + i7*I0*I1*I3*I4*I5*I6 + i6*I0*I1*I3*I4*I5 + i5*I0*I1*I3*I4 + i4*I0*I1*I3 + i3*I0*I1 + i1*I0 + i0
                                            Tl[:,s] = T[i0, i1, :, i3, i4, i5, i6, i7, i8, i9, i10]
    return Tl


@njit(nogil=True, parallel=True)
def unfold4_order11(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10 = dims
    for i10 in prange(I10):
        for i9 in range(I9):
            for i8 in range(I8):
                for i7 in range(I7):
                    for i6 in range(I6):
                        for i5 in range(I5):
                            for i4 in range(I4):
                                for i2 in range(I2):
                                    for i1 in range(I1):
                                        for i0 in range(I0):
                                            s = i10*I0*I1*I2*I4*I5*I6*I7*I8*I9 + i9*I0*I1*I2*I4*I5*I6*I7*I8 + i8*I0*I1*I2*I4*I5*I6*I7 + i7*I0*I1*I2*I4*I5*I6 + i6*I0*I1*I2*I4*I5 + i5*I0*I1*I2*I4 + i4*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                            Tl[:,s] = T[i0, i1, i2, :, i4, i5, i6, i7, i8, i9, i10]
    return Tl


@njit(nogil=True, parallel=True)
def unfold5_order11(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10 = dims
    for i10 in prange(I10):
        for i9 in range(I9):
            for i8 in range(I8):
                for i7 in range(I7):
                    for i6 in range(I6):
                        for i5 in range(I5):
                            for i3 in range(I3):
                                for i2 in range(I2):
                                    for i1 in range(I1):
                                        for i0 in range(I0):
                                            s = i10*I0*I1*I2*I3*I5*I6*I7*I8*I9 + i9*I0*I1*I2*I3*I5*I6*I7*I8 + i8*I0*I1*I2*I3*I5*I6*I7 + i7*I0*I1*I2*I3*I5*I6 + i6*I0*I1*I2*I3*I5 + i5*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                            Tl[:,s] = T[i0, i1, i2, i3, :, i5, i6, i7, i8, i9, i10]
    return Tl


@njit(nogil=True, parallel=True)
def unfold6_order11(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10 = dims
    for i10 in prange(I10):
        for i9 in range(I9):
            for i8 in range(I8):
                for i7 in range(I7):
                    for i6 in range(I6):
                        for i4 in range(I4):
                            for i3 in range(I3):
                                for i2 in range(I2):
                                    for i1 in range(I1):
                                        for i0 in range(I0):
                                            s = i10*I0*I1*I2*I3*I4*I6*I7*I8*I9 + i9*I0*I1*I2*I3*I4*I6*I7*I8 + i8*I0*I1*I2*I3*I4*I6*I7 + i7*I0*I1*I2*I3*I4*I6 + i6*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                            Tl[:,s] = T[i0, i1, i2, i3, i4, :, i6, i7, i8, i9, i10]
    return Tl


@njit(nogil=True, parallel=True)
def unfold7_order11(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10 = dims
    for i10 in prange(I10):
        for i9 in range(I9):
            for i8 in range(I8):
                for i7 in range(I7):
                    for i5 in range(I5):
                        for i4 in range(I4):
                            for i3 in range(I3):
                                for i2 in range(I2):
                                    for i1 in range(I1):
                                        for i0 in range(I0):
                                            s = i10*I0*I1*I2*I3*I4*I5*I7*I8*I9 + i9*I0*I1*I2*I3*I4*I5*I7*I8 + i8*I0*I1*I2*I3*I4*I5*I7 + i7*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                            Tl[:,s] = T[i0, i1, i2, i3, i4, i5, :, i7, i8, i9, i10]
    return Tl


@njit(nogil=True, parallel=True)
def unfold8_order11(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10 = dims
    for i10 in prange(I10):
        for i9 in range(I9):
            for i8 in range(I8):
                for i6 in range(I6):
                    for i5 in range(I5):
                        for i4 in range(I4):
                            for i3 in range(I3):
                                for i2 in range(I2):
                                    for i1 in range(I1):
                                        for i0 in range(I0):
                                            s = i10*I0*I1*I2*I3*I4*I5*I6*I8*I9 + i9*I0*I1*I2*I3*I4*I5*I6*I8 + i8*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                            Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, :, i8, i9, i10]
    return Tl


@njit(nogil=True, parallel=True)
def unfold9_order11(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10 = dims
    for i10 in prange(I10):
        for i9 in range(I9):
            for i7 in range(I7):
                for i6 in range(I6):
                    for i5 in range(I5):
                        for i4 in range(I4):
                            for i3 in range(I3):
                                for i2 in range(I2):
                                    for i1 in range(I1):
                                        for i0 in range(I0):
                                            s = i10*I0*I1*I2*I3*I4*I5*I6*I7*I9 + i9*I0*I1*I2*I3*I4*I5*I6*I7 + i7*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                            Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, i7, :, i9, i10]
    return Tl


@njit(nogil=True, parallel=True)
def unfold10_order11(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10 = dims
    for i10 in prange(I10):
        for i8 in range(I8):
            for i7 in range(I7):
                for i6 in range(I6):
                    for i5 in range(I5):
                        for i4 in range(I4):
                            for i3 in range(I3):
                                for i2 in range(I2):
                                    for i1 in range(I1):
                                        for i0 in range(I0):
                                            s = i10*I0*I1*I2*I3*I4*I5*I6*I7*I8 + i8*I0*I1*I2*I3*I4*I5*I6*I7 + i7*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                            Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, i7, i8, :, i10]
    return Tl


@njit(nogil=True, parallel=True)
def unfold11_order11(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10 = dims
    for i9 in prange(I9):
        for i8 in range(I8):
            for i7 in range(I7):
                for i6 in range(I6):
                    for i5 in range(I5):
                        for i4 in range(I4):
                            for i3 in range(I3):
                                for i2 in range(I2):
                                    for i1 in range(I1):
                                        for i0 in range(I0):
                                            s = i9*I0*I1*I2*I3*I4*I5*I6*I7*I8 + i8*I0*I1*I2*I3*I4*I5*I6*I7 + i7*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                            Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, :]
    return Tl


@njit(nogil=True, parallel=True)
def unfold1_order12(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11 = dims
    for i11 in prange(I11):
        for i10 in range(I10):
            for i9 in range(I9):
                for i8 in range(I8):
                    for i7 in range(I7):
                        for i6 in range(I6):
                            for i5 in range(I5):
                                for i4 in range(I4):
                                    for i3 in range(I3):
                                        for i2 in range(I2):
                                            for i1 in range(I1):
                                                s = i11*I1*I2*I3*I4*I5*I6*I7*I8*I9*I10 + i10*I1*I2*I3*I4*I5*I6*I7*I8*I9 + i9*I1*I2*I3*I4*I5*I6*I7*I8 + i8*I1*I2*I3*I4*I5*I6*I7 + i7*I1*I2*I3*I4*I5*I6 + i6*I1*I2*I3*I4*I5 + i5*I1*I2*I3*I4 + i4*I1*I2*I3 + i3*I1*I2 + i2*I1 + i1
                                                Tl[:,s] = T[:, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11]
    return Tl


@njit(nogil=True, parallel=True)
def unfold2_order12(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11 = dims
    for i11 in prange(I11):
        for i10 in range(I10):
            for i9 in range(I9):
                for i8 in range(I8):
                    for i7 in range(I7):
                        for i6 in range(I6):
                            for i5 in range(I5):
                                for i4 in range(I4):
                                    for i3 in range(I3):
                                        for i2 in range(I2):
                                            for i0 in range(I0):
                                                s = i11*I0*I2*I3*I4*I5*I6*I7*I8*I9*I10 + i10*I0*I2*I3*I4*I5*I6*I7*I8*I9 + i9*I0*I2*I3*I4*I5*I6*I7*I8 + i8*I0*I2*I3*I4*I5*I6*I7 + i7*I0*I2*I3*I4*I5*I6 + i6*I0*I2*I3*I4*I5 + i5*I0*I2*I3*I4 + i4*I0*I2*I3 + i3*I0*I2 + i2*I0 + i0
                                                Tl[:,s] = T[i0, :, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11]
    return Tl


@njit(nogil=True, parallel=True)
def unfold3_order12(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11 = dims
    for i11 in prange(I11):
        for i10 in range(I10):
            for i9 in range(I9):
                for i8 in range(I8):
                    for i7 in range(I7):
                        for i6 in range(I6):
                            for i5 in range(I5):
                                for i4 in range(I4):
                                    for i3 in range(I3):
                                        for i1 in range(I1):
                                            for i0 in range(I0):
                                                s = i11*I0*I1*I3*I4*I5*I6*I7*I8*I9*I10 + i10*I0*I1*I3*I4*I5*I6*I7*I8*I9 + i9*I0*I1*I3*I4*I5*I6*I7*I8 + i8*I0*I1*I3*I4*I5*I6*I7 + i7*I0*I1*I3*I4*I5*I6 + i6*I0*I1*I3*I4*I5 + i5*I0*I1*I3*I4 + i4*I0*I1*I3 + i3*I0*I1 + i1*I0 + i0
                                                Tl[:,s] = T[i0, i1, :, i3, i4, i5, i6, i7, i8, i9, i10, i11]
    return Tl


@njit(nogil=True, parallel=True)
def unfold4_order12(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11 = dims
    for i11 in prange(I11):
        for i10 in range(I10):
            for i9 in range(I9):
                for i8 in range(I8):
                    for i7 in range(I7):
                        for i6 in range(I6):
                            for i5 in range(I5):
                                for i4 in range(I4):
                                    for i2 in range(I2):
                                        for i1 in range(I1):
                                            for i0 in range(I0):
                                                s = i11*I0*I1*I2*I4*I5*I6*I7*I8*I9*I10 + i10*I0*I1*I2*I4*I5*I6*I7*I8*I9 + i9*I0*I1*I2*I4*I5*I6*I7*I8 + i8*I0*I1*I2*I4*I5*I6*I7 + i7*I0*I1*I2*I4*I5*I6 + i6*I0*I1*I2*I4*I5 + i5*I0*I1*I2*I4 + i4*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                                Tl[:,s] = T[i0, i1, i2, :, i4, i5, i6, i7, i8, i9, i10, i11]
    return Tl


@njit(nogil=True, parallel=True)
def unfold5_order12(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11 = dims
    for i11 in prange(I11):
        for i10 in range(I10):
            for i9 in range(I9):
                for i8 in range(I8):
                    for i7 in range(I7):
                        for i6 in range(I6):
                            for i5 in range(I5):
                                for i3 in range(I3):
                                    for i2 in range(I2):
                                        for i1 in range(I1):
                                            for i0 in range(I0):
                                                s = i11*I0*I1*I2*I3*I5*I6*I7*I8*I9*I10 + i10*I0*I1*I2*I3*I5*I6*I7*I8*I9 + i9*I0*I1*I2*I3*I5*I6*I7*I8 + i8*I0*I1*I2*I3*I5*I6*I7 + i7*I0*I1*I2*I3*I5*I6 + i6*I0*I1*I2*I3*I5 + i5*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                                Tl[:,s] = T[i0, i1, i2, i3, :, i5, i6, i7, i8, i9, i10, i11]
    return Tl


@njit(nogil=True, parallel=True)
def unfold6_order12(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11 = dims
    for i11 in prange(I11):
        for i10 in range(I10):
            for i9 in range(I9):
                for i8 in range(I8):
                    for i7 in range(I7):
                        for i6 in range(I6):
                            for i4 in range(I4):
                                for i3 in range(I3):
                                    for i2 in range(I2):
                                        for i1 in range(I1):
                                            for i0 in range(I0):
                                                s = i11*I0*I1*I2*I3*I4*I6*I7*I8*I9*I10 + i10*I0*I1*I2*I3*I4*I6*I7*I8*I9 + i9*I0*I1*I2*I3*I4*I6*I7*I8 + i8*I0*I1*I2*I3*I4*I6*I7 + i7*I0*I1*I2*I3*I4*I6 + i6*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                                Tl[:,s] = T[i0, i1, i2, i3, i4, :, i6, i7, i8, i9, i10, i11]
    return Tl


@njit(nogil=True, parallel=True)
def unfold7_order12(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11 = dims
    for i11 in prange(I11):
        for i10 in range(I10):
            for i9 in range(I9):
                for i8 in range(I8):
                    for i7 in range(I7):
                        for i5 in range(I5):
                            for i4 in range(I4):
                                for i3 in range(I3):
                                    for i2 in range(I2):
                                        for i1 in range(I1):
                                            for i0 in range(I0):
                                                s = i11*I0*I1*I2*I3*I4*I5*I7*I8*I9*I10 + i10*I0*I1*I2*I3*I4*I5*I7*I8*I9 + i9*I0*I1*I2*I3*I4*I5*I7*I8 + i8*I0*I1*I2*I3*I4*I5*I7 + i7*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                                Tl[:,s] = T[i0, i1, i2, i3, i4, i5, :, i7, i8, i9, i10, i11]
    return Tl


@njit(nogil=True, parallel=True)
def unfold8_order12(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11 = dims
    for i11 in prange(I11):
        for i10 in range(I10):
            for i9 in range(I9):
                for i8 in range(I8):
                    for i6 in range(I6):
                        for i5 in range(I5):
                            for i4 in range(I4):
                                for i3 in range(I3):
                                    for i2 in range(I2):
                                        for i1 in range(I1):
                                            for i0 in range(I0):
                                                s = i11*I0*I1*I2*I3*I4*I5*I6*I8*I9*I10 + i10*I0*I1*I2*I3*I4*I5*I6*I8*I9 + i9*I0*I1*I2*I3*I4*I5*I6*I8 + i8*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                                Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, :, i8, i9, i10, i11]
    return Tl


@njit(nogil=True, parallel=True)
def unfold9_order12(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11 = dims
    for i11 in prange(I11):
        for i10 in range(I10):
            for i9 in range(I9):
                for i7 in range(I7):
                    for i6 in range(I6):
                        for i5 in range(I5):
                            for i4 in range(I4):
                                for i3 in range(I3):
                                    for i2 in range(I2):
                                        for i1 in range(I1):
                                            for i0 in range(I0):
                                                s = i11*I0*I1*I2*I3*I4*I5*I6*I7*I9*I10 + i10*I0*I1*I2*I3*I4*I5*I6*I7*I9 + i9*I0*I1*I2*I3*I4*I5*I6*I7 + i7*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                                Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, i7, :, i9, i10, i11]
    return Tl


@njit(nogil=True, parallel=True)
def unfold10_order12(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11 = dims
    for i11 in prange(I11):
        for i10 in range(I10):
            for i8 in range(I8):
                for i7 in range(I7):
                    for i6 in range(I6):
                        for i5 in range(I5):
                            for i4 in range(I4):
                                for i3 in range(I3):
                                    for i2 in range(I2):
                                        for i1 in range(I1):
                                            for i0 in range(I0):
                                                s = i11*I0*I1*I2*I3*I4*I5*I6*I7*I8*I10 + i10*I0*I1*I2*I3*I4*I5*I6*I7*I8 + i8*I0*I1*I2*I3*I4*I5*I6*I7 + i7*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                                Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, i7, i8, :, i10, i11]
    return Tl


@njit(nogil=True, parallel=True)
def unfold11_order12(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11 = dims
    for i11 in prange(I11):
        for i9 in range(I9):
            for i8 in range(I8):
                for i7 in range(I7):
                    for i6 in range(I6):
                        for i5 in range(I5):
                            for i4 in range(I4):
                                for i3 in range(I3):
                                    for i2 in range(I2):
                                        for i1 in range(I1):
                                            for i0 in range(I0):
                                                s = i11*I0*I1*I2*I3*I4*I5*I6*I7*I8*I9 + i9*I0*I1*I2*I3*I4*I5*I6*I7*I8 + i8*I0*I1*I2*I3*I4*I5*I6*I7 + i7*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                                Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, :, i11]
    return Tl


@njit(nogil=True, parallel=True)
def unfold12_order12(T, Tl, dims):
    I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11 = dims
    for i10 in prange(I10):
        for i9 in range(I9):
            for i8 in range(I8):
                for i7 in range(I7):
                    for i6 in range(I6):
                        for i5 in range(I5):
                            for i4 in range(I4):
                                for i3 in range(I3):
                                    for i2 in range(I2):
                                        for i1 in range(I1):
                                            for i0 in range(I0):
                                                s = i10*I0*I1*I2*I3*I4*I5*I6*I7*I8*I9 + i9*I0*I1*I2*I3*I4*I5*I6*I7*I8 + i8*I0*I1*I2*I3*I4*I5*I6*I7 + i7*I0*I1*I2*I3*I4*I5*I6 + i6*I0*I1*I2*I3*I4*I5 + i5*I0*I1*I2*I3*I4 + i4*I0*I1*I2*I3 + i3*I0*I1*I2 + i2*I0*I1 + i1*I0 + i0
                                                Tl[:,s] = T[i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, :]
    return Tl


@njit(nogil=True, parallel=True)
def tt_error_order3(T, G0, G1, G2, dims, L):
    a, b, c = dims
    T_approx = empty(dims, dtype=float64)

    for i0 in prange(a):
        for i1 in range(b):
            for i2 in range(c):
                A = G0[i0, :]
                B = dot(A, G1[:, i1, :])
                T_approx[i0, i1, i2] = dot(B, G2[:, i2])

    return T_approx


@njit(nogil=True, parallel=True)
def tt_error_order4(T, G0, G1, G2, G3, dims, L):
    a, b, c, d = dims
    T_approx = empty(dims, dtype=float64)

    for i0 in prange(a):
        for i1 in range(b):
            for i2 in range(c):
                for i3 in range(d):
                    A = G0[i0,:]
                    B = dot(A, G1[:,i1,:])
                    C = dot(B, G2[:,i2,:])
                    T_approx[i0,i1,i2,i3] = dot(C, G3[:,i3])

    return T_approx


@njit(nogil=True, parallel=True)
def tt_error_order5(T, G0, G1, G2, G3, G4, dims, L):
    a, b, c, d, e = dims
    T_approx = empty(dims, dtype=float64)

    for i0 in prange(a):
        for i1 in range(b):
            for i2 in range(c):
                for i3 in range(d):
                    for i4 in range(e):
                        A = G0[i0,:]
                        B = dot(A, G1[:,i1,:])
                        C = dot(B, G2[:,i2,:])
                        D = dot(C, G3[:,i3,:])
                        T_approx[i0,i1,i2,i3,i4] = dot(D, G4[:,i4])

    return T_approx


@njit(nogil=True, parallel=True)
def tt_error_order6(T, G0, G1, G2, G3, G4, G5, dims, L):
    a, b, c, d, e, f = dims
    T_approx = empty(dims, dtype=float64)

    for i0 in prange(a):
        for i1 in range(b):
            for i2 in range(c):
                for i3 in range(d):
                    for i4 in range(e):
                        for i5 in range(f):
                            A = G0[i0,:]
                            B = dot(A, G1[:,i1,:])
                            C = dot(B, G2[:,i2,:])
                            D = dot(C, G3[:,i3,:])
                            E = dot(D, G4[:,i4,:])
                            T_approx[i0,i1,i2,i3,i4,i5] = dot(E, G5[:,i5])

    return T_approx


@njit(nogil=True, parallel=True)
def tt_error_order7(T, G0, G1, G2, G3, G4, G5, G6, dims, L):
    a, b, c, d, e, f, g = dims
    T_approx = empty(dims, dtype=float64)

    for i0 in prange(a):
        for i1 in range(b):
            for i2 in range(c):
                for i3 in range(d):
                    for i4 in range(e):
                        for i5 in range(f):
                            for i6 in range(g):
                                A = G0[i0,:]
                                B = dot(A, G1[:,i1,:])
                                C = dot(B, G2[:,i2,:])
                                D = dot(C, G3[:,i3,:])
                                E = dot(D, G4[:,i4,:])
                                F = dot(E, G5[:,i5,:])
                                T_approx[i0,i1,i2,i3,i4,i5,i6] = dot(F, G6[:,i6])

    return T_approx


@njit(nogil=True, parallel=True)
def tt_error_order8(T, G0, G1, G2, G3, G4, G5, G6, G7, dims, L):
    a, b, c, d, e, f, g, h = dims
    T_approx = empty(dims, dtype=float64)

    for i0 in prange(a):
        for i1 in range(b):
            for i2 in range(c):
                for i3 in range(d):
                    for i4 in range(e):
                        for i5 in range(f):
                            for i6 in range(g):
                                for i7 in range(h):
                                    A = G0[i0,:]
                                    B = dot(A, G1[:,i1,:])
                                    C = dot(B, G2[:,i2,:])
                                    D = dot(C, G3[:,i3,:])
                                    E = dot(D, G4[:,i4,:])
                                    F = dot(E, G5[:,i5,:])
                                    G = dot(F, G6[:,i6,:])
                                    T_approx[i0,i1,i2,i3,i4,i5,i6,i7] = dot(G, G7[:,i7])

    return T_approx


@njit(nogil=True, parallel=True)
def tt_error_order9(T, G0, G1, G2, G3, G4, G5, G6, G7, G8, dims, L):
    a, b, c, d, e, f, g, h, i = dims
    T_approx = empty(dims, dtype=float64)

    for i0 in prange(a):
        for i1 in range(b):
            for i2 in range(c):
                for i3 in range(d):
                    for i4 in range(e):
                        for i5 in range(f):
                            for i6 in range(g):
                                for i7 in range(h):
                                    for i8 in range(i):
                                        A = G0[i0,:]
                                        B = dot(A, G1[:,i1,:])
                                        C = dot(B, G2[:,i2,:])
                                        D = dot(C, G3[:,i3,:])
                                        E = dot(D, G4[:,i4,:])
                                        F = dot(E, G5[:,i5,:])
                                        G = dot(F, G6[:,i6,:])
                                        H = dot(G, G7[:,i7,:])
                                        T_approx[i0,i1,i2,i3,i4,i5,i6,i7,i8] = dot(H, G8[:,i8])

    return T_approx


@njit(nogil=True, parallel=True)
def tt_error_order10(T, G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, dims, L):
    a, b, c, d, e, f, g, h, i, j = dims
    T_approx = empty(dims, dtype=float64)

    for i0 in prange(a):
        for i1 in range(b):
            for i2 in range(c):
                for i3 in range(d):
                    for i4 in range(e):
                        for i5 in range(f):
                            for i6 in range(g):
                                for i7 in range(h):
                                    for i8 in range(i):
                                        for i9 in range(j):
                                            A = G0[i0,:]
                                            B = dot(A, G1[:,i1,:])
                                            C = dot(B, G2[:,i2,:])
                                            D = dot(C, G3[:,i3,:])
                                            E = dot(D, G4[:,i4,:])
                                            F = dot(E, G5[:,i5,:])
                                            G = dot(F, G6[:,i6,:])
                                            H = dot(G, G7[:,i7,:])
                                            I = dot(H, G8[:,i8,:])
                                            T_approx[i0,i1,i2,i3,i4,i5,i6,i7,i8,i9] = dot(I, G9[:,i9])

    return T_approx


@njit(nogil=True, parallel=True)
def tt_error_order11(T, G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, dims, L):
    a, b, c, d, e, f, g, h, i, j, k = dims
    T_approx = empty(dims, dtype=float64)

    for i0 in prange(a):
        for i1 in range(b):
            for i2 in range(c):
                for i3 in range(d):
                    for i4 in range(e):
                        for i5 in range(f):
                            for i6 in range(g):
                                for i7 in range(h):
                                    for i8 in range(i):
                                        for i9 in range(j):
                                            for i10 in range(k):
                                                A = G0[i0,:]
                                                B = dot(A, G1[:,i1,:])
                                                C = dot(B, G2[:,i2,:])
                                                D = dot(C, G3[:,i3,:])
                                                E = dot(D, G4[:,i4,:])
                                                F = dot(E, G5[:,i5,:])
                                                G = dot(F, G6[:,i6,:])
                                                H = dot(G, G7[:,i7,:])
                                                I = dot(H, G8[:,i8,:])
                                                J = dot(I, G9[:,i9,:])
                                                T_approx[i0,i1,i2,i3,i4,i5,i6,i7,i8,i9,i10] = dot(J, G10[:,i10])

    return T_approx


@njit(nogil=True, parallel=True)
def tt_error_order12(T, G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11, dims, L):
    a, b, c, d, e, f, g, h, i, j, k, m = dims
    T_approx = empty(dims, dtype=float64)

    for i0 in prange(a):
        for i1 in range(b):
            for i2 in range(c):
                for i3 in range(d):
                    for i4 in range(e):
                        for i5 in range(f):
                            for i6 in range(g):
                                for i7 in range(h):
                                    for i8 in range(i):
                                        for i9 in range(j):
                                            for i10 in range(k):
                                                for i11 in range(m):
                                                    A = G0[i0,:]
                                                    B = dot(A, G1[:,i1,:])
                                                    C = dot(B, G2[:,i2,:])
                                                    D = dot(C, G3[:,i3,:])
                                                    E = dot(D, G4[:,i4,:])
                                                    F = dot(E, G5[:,i5,:])
                                                    G = dot(F, G6[:,i6,:])
                                                    H = dot(G, G7[:,i7,:])
                                                    I = dot(H, G8[:,i8,:])
                                                    J = dot(I, G9[:,i9,:])
                                                    K = dot(J, G10[:,i10,:])
                                                    T_approx[i0,i1,i2,i3,i4,i5,i6,i7,i8,i9,i10,i11] = dot(K, G11[:,i11])

    return T_approx


@njit(nogil=True)
def sparse_multilin_scatter(out, values, groups, indices, factor):
    """
    Accumulate one mode of a sparse multilinear contraction.
    """

    ncols = values.shape[1]
    r = factor.shape[0]
    for k in range(values.shape[0]):
        group = groups[k]
        index = indices[k]
        for j in range(r):
            scale = factor[j, index]
            for p in range(ncols):
                out[group, j*ncols+p] += scale * values[k, p]

    return


def sparse_multilin_mult_blocked(UT, values, keys, mode, S, memory_fraction, profile=False):
    """
    Complete the remaining contractions in blocks of the already compressed columns.
    Write the disjoint blocks directly into S, without recomputing previous contractions.
    """

    width = values.shape[1]
    core = S.reshape((-1, width))
    plan = []
    multiplier = 1
    previous_size = 0
    peak_size = 0

    # The grouping maps are independent of the column block.
    for l in range(mode, 0, -1):
        remaining = np.delete(keys, l, axis=1)
        unique, groups = np.unique(remaining, axis=0, return_inverse=True)
        multiplier *= UT[l].shape[0]
        size = len(unique) * multiplier
        peak_size = max(peak_size, previous_size + size)
        plan.append((l, len(unique), groups, keys[:, l]))
        previous_size = size
        keys = unique
        del remaining

    factor = UT[0][:, keys[:, 0]]
    # Include the final matrix product, whose block is copied directly into S.
    peak_size = max(peak_size, previous_size + core.shape[0])
    bytes_per_column = 8 * peak_size

    start = 0
    while start < width:
        # The current values and grouping maps are already resident. Reserve space
        # for the unwritten part of S, and leave a margin for other allocations.
        remaining_core = 8 * core.shape[0] * (width - start)
        available = psutil.virtual_memory().available
        budget = int(max(0, available - remaining_core) * memory_fraction)
        block_width = min(width - start, budget // bytes_per_column)
        if block_width < 1:
            raise MemoryError('Insufficient memory for a sparse multilinear contraction block.')

        stop = start + block_width
        if profile:
            print(f"    MLSVD blocked columns {start}:{stop}/{width} | "
                  f"temporary budget: {budget / 2**30:.3f} GiB | "
                  f"estimated peak: {bytes_per_column * block_width / 2**30:.3f} GiB | "
                  f"RAM: {psutil.Process().memory_info().rss / 2**30:.3f} GiB", flush=True)
        block = values[:, start:stop]
        for l, ngroups, groups, indices in plan:
            out = zeros((ngroups, UT[l].shape[0] * block.shape[1]), dtype=float64)
            sparse_multilin_scatter(out, block, groups, indices, UT[l])
            block = out
            del out

        result = np.dot(factor, block)
        core[:, start:stop] = result.reshape((core.shape[0], block_width))
        del result, block
        start = stop

    return S


def sparse_multilin_mult_grouped(UT, data, idxs, S, memory_fraction=0.5, profile=False):
    """
    Contract sparse tensor modes in reverse order, reusing common fibers.
    Switch to blocked contractions if the next intermediate exceeds the available RAM budget.
    """

    L = len(UT)

    if len(data) == 0:
        S.fill(0)
        return S

    keys = idxs
    values = np.asarray(data, dtype=float64).reshape((-1, 1))
    for mode in range(L-1, 0, -1):
        remaining = np.delete(keys, mode, axis=1)
        unique, groups = np.unique(remaining, axis=0, return_inverse=True)
        ncols = UT[mode].shape[0] * values.shape[1]
        required_memory = 8 * len(unique) * ncols

        # S was allocated with empty, so reserve its storage even if its pages
        # are not resident yet. The current intermediate is already in RAM.
        available_memory = psutil.virtual_memory().available
        budget = max(0, available_memory - S.nbytes) * memory_fraction
        if profile:
            print(f"MLSVD contraction mode {mode+1} | "
                  f"values: {values.nbytes / 2**30:.3f} GiB | "
                  f"out: {required_memory / 2**30:.3f} GiB | "
                  f"temporary budget: {budget / 2**30:.3f} GiB | "
                  f"RAM: {psutil.Process().memory_info().rss / 2**30:.3f} GiB", flush=True)
        if required_memory > budget:
            if profile:
                print("Switching to blocked sparse multilinear multiplication", flush=True)
            del remaining, unique, groups
            return sparse_multilin_mult_blocked(UT, values, keys, mode, S, memory_fraction, profile)

        out = zeros((len(unique), ncols), dtype=float64)
        sparse_multilin_scatter(out, values, groups, keys[:, mode], UT[mode])
        values, keys = out, unique
        del out, remaining, unique, groups

    np.dot(UT[0][:, keys[:, 0]], values, out=S.reshape((UT[0].shape[0], -1)))

    return S


@njit(inline='always')
def fiber_merge_winner(buffers, positions, left, right):
    """
    Compare two run heads, breaking ties in favor of the earlier run.
    """

    if left < 0:
        return right
    if right < 0:
        return left

    a = buffers[left, positions[left]]['key']
    b = buffers[right, positions[right]]['key']
    for col in range(len(a)):
        if a[col] < b[col]:
            return left
        if a[col] > b[col]:
            return right

    return min(left, right)


@njit(nogil=True)
def merge_fiber_buffers(buffers, positions, counts, output, offset):
    """
    Merge the current input buffers into output, stopping when the output is full or an input needs refilling.
    A tournament tree reduces the number of key comparisons per record and preserves stable run ordering.
    """

    n = len(counts)
    leaves = 1
    while leaves < n:
        leaves *= 2

    tree = np.full(2*leaves, -1, dtype=np.int64)
    for j in range(n):
        if positions[j] < counts[j]:
            tree[leaves+j] = j
    for j in range(leaves-1, 0, -1):
        tree[j] = fiber_merge_winner(buffers, positions, tree[2*j], tree[2*j+1])

    while offset < len(output):
        best = tree[1]
        if best < 0:
            break

        output[offset] = buffers[best, positions[best]]
        offset += 1
        positions[best] += 1
        if positions[best] == counts[best]:
            # Do not choose another run until this one has been refilled or marked exhausted.
            return offset, best

        j = (leaves+best)//2
        while j > 0:
            tree[j] = fiber_merge_winner(buffers, positions, tree[2*j], tree[2*j+1])
            j //= 2

    return offset, -1


def read_fiber_buffer(source, buffer, count):
    """
    Read exactly count records into a reusable buffer, without creating a temporary array.
    """

    view = memoryview(buffer[:count]).cast('B')
    offset = 0
    while offset < len(view):
        n = source.readinto(view[offset:])
        if not n:
            raise OSError('Unexpected end of a sorted fiber run.')
        offset += n

    return


def merge_sorted_fibers(sources, destination, record_type, buffer_bytes=8*1024**2):
    """
    Merge sorted fiber-record files using fixed-size input and output buffers, without mapping the files into RAM.
    Records with equal keys retain their original run order.

    Inputs
    ------
    sources: list of str
        Paths to sorted NumPy record files with matching structured dtypes.
    destination: str
        Path to the merged NumPy record file.
    record_type: NumPy dtype
        Structured dtype containing the fiber key, row and value.
    buffer_bytes: int
        Maximum size in bytes of each buffer, unless one record exceeds this size. Default is 8 MiB.
    """

    with ExitStack() as stack:
        runs = [stack.enter_context(open(path, 'rb', buffering=0)) for path in sources]
        lengths = []
        for run in runs:
            version = np.lib.format.read_magic(run)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(run)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(run)
            else:
                raise ValueError('Unsupported sorted fiber run format.')
            if len(shape) != 1 or dtype != record_type:
                raise ValueError('Invalid sorted fiber run shape or dtype.')
            lengths.append(shape[0])

        total = sum(lengths)
        if not runs or total == 0:
            raise ValueError('Cannot merge empty sorted fiber runs.')

        capacity = max(1, buffer_bytes // record_type.itemsize)
        input_size = min(capacity, max(lengths))
        output_size = min(capacity, total)
        buffers = np.empty((len(runs), input_size), dtype=record_type)
        output = np.empty(output_size, dtype=record_type)
        remaining = np.asarray(lengths, dtype=np.int64)
        counts = np.zeros(len(runs), dtype=np.int64)
        positions = np.zeros(len(runs), dtype=np.int64)

        def refill(j):
            count = min(input_size, int(remaining[j]))
            if count:
                read_fiber_buffer(runs[j], buffers[j], count)
            remaining[j] -= count
            counts[j] = count
            positions[j] = 0

        for j in range(len(runs)):
            refill(j)

        header = {'descr': np.lib.format.dtype_to_descr(record_type),
                  'fortran_order': False, 'shape': (total,)}
        with open(destination, 'wb', buffering=0) as target:
            np.lib.format.write_array_header_1_0(target, header)
            written, offset = 0, 0
            while written + offset < total:
                offset, exhausted = merge_fiber_buffers(buffers, positions, counts, output, offset)
                if exhausted >= 0:
                    refill(exhausted)
                if offset == len(output) or written + offset == total:
                    output[:offset].tofile(target)
                    written += offset
                    offset = 0
                elif exhausted < 0:
                    raise OSError('Sorted fiber runs ended before all records were merged.')

    return


def write_sorted_fiber_run(data, idxs, mode_col, other_cols, record_type, path, buffer_bytes=8*1024**2):
    """
    Sort one block by fiber keys and write the records sequentially in small batches.
    The input arrays are RAM blocks, and no full structured record array is allocated.
    """

    # The coordinates are nonnegative, so sorting the original integer columns
    # is equivalent to sorting the unsigned keys stored in the output records.
    order = np.lexsort(tuple(idxs[:, col] for col in other_cols[::-1]))
    # Bound the memory used to gather and write sorted records.
    batch_size = min(max(1, len(data)//4), max(1, buffer_bytes // record_type.itemsize))
    records = np.empty(batch_size, dtype=record_type)
    header = {'descr': np.lib.format.dtype_to_descr(record_type),
              'fortran_order': False, 'shape': (len(data),)}

    with open(path, 'wb', buffering=0) as output:
        np.lib.format.write_array_header_1_0(output, header)
        for start in range(0, len(data), batch_size):
            stop = min(start + batch_size, len(data))
            positions = order[start:stop]
            rec = records[:stop-start]
            block = idxs[positions]
            for j, col in enumerate(other_cols):
                rec['key'][:, j] = block[:, col]
            rec['row'] = block[:, mode_col]
            rec['value'] = data[positions]
            rec.tofile(output)
            del block

    return path


def fiber_record_type(idxs, L, dims=None):
    """
    Choose the smallest supported coordinate type without scanning the tensor. When supplied, dims contains the 
    validated tensor dimensions. Otherwise, the integer dtype of the original coordinates provides a safe upper bound.
    Tensor values always remain float64.
    """

    limit = np.iinfo(np.uint32).max
    if dims is None:
        compact = idxs.dtype.kind in 'iu' and np.iinfo(idxs.dtype).max <= limit
    else:
        compact = all(int(d)-1 <= limit for d in dims)
    coord_type = '<u4' if compact else '<u8'

    return np.dtype([('key', coord_type, (L-1,)), ('row', coord_type), ('value', '<f8')])


def fiber_merge_plan(n_runs, record_type):
    """
    Choose the merge fan-in and buffer size using 2% of currently available RAM, capped at 512 MiB. Prefer fewer merge 
    passes by sharing the budget between more input buffers, down to 1 MiB where possible. At very low memory, a
    two-way merge can use smaller buffers. Limit simultaneously open files.
    """

    if n_runs < 2:
        return n_runs, 8*1024**2

    itemsize = record_type.itemsize
    budget = min(512*1024**2, int(psutil.virtual_memory().available * 0.1))
    if budget < 3*itemsize:
        raise MemoryError('Insufficient memory for external fiber merge buffers.')

    min_buffer = max(itemsize, min(1024**2, budget//3))
    fan_in = min(n_runs, 128, max(2, budget//min_buffer-1))
    buffer_bytes = min(64*1024**2, budget//(fan_in+1))
    buffer_bytes = (buffer_bytes//itemsize)*itemsize

    return fan_in, buffer_bytes


def sparse_norm_source(A, stack):
    """
    Open the backing file of a shared memmap for independent block mappings. Ordinary arrays and private copy-on-write 
    mappings must be read in place.
    """

    owner = A
    while isinstance(getattr(owner, 'base', None), np.ndarray):
        owner = owner.base

    if not isinstance(owner, np.memmap) or not isinstance(owner.base, mmap.mmap) or owner.mode == 'c':
        return None

    source = stack.enter_context(open(owner.filename, 'rb'))

    return source, owner


@contextmanager
def sparse_norm_block(A, source, start, stop):
    """
    Map only the current block and release its mapping when the block is processed.
    The original array and its mapping remain unchanged.
    """

    block = A[start:stop]

    if source is None or block.size == 0:
        yield np.asarray(block)
        return

    handle, owner = source
    offset = owner.offset + block.ctypes.data - owner.ctypes.data
    low = offset
    high = offset + block.itemsize

    for size, stride in zip(block.shape, block.strides):
        delta = (size-1)*stride
        low += min(0, delta)
        high += max(0, delta)

    aligned = low - low % mmap.ALLOCATIONGRANULARITY

    with mmap.mmap(handle.fileno(), high-aligned, access=mmap.ACCESS_READ, offset=aligned) as mapping:
        values = np.ndarray(block.shape, dtype=block.dtype, buffer=mapping, 
                            offset=offset-aligned, strides=block.strides)
        yield values

    return


def sorted_fibers(data, idxs, mode, ordering, tempdir, profile=False, dims=None):
    """
    Externally sort sparse entries by fiber keys for one unfolding mode. Independent runs are sorted in parallel using 
    the configured number of Numba threads. The total memory budget is shared by all workers and sorted records are 
    written in small batches.

    Inputs
    ------
    data, idxs: arrays or memmaps
        Sparse tensor values and zero-based coordinates.
    mode: int
        Logical mode whose fibers will be grouped.
    ordering: sequence of ints
        Physical index column corresponding to each logical tensor mode.
    tempdir: str
        Directory in which intermediate sorted runs are stored.
    profile: bool
        Whether to report the times of run creation and external merging.
    dims: sequence of ints or None
        Validated tensor dimensions, used to select the coordinate type of the temporary records. If None, the original 
        coordinate dtype determines the type.

    Outputs
    -------
    records: structured memmap
        Sorted tensor entries with key (other modes), row and value fields.
    """

    L = len(ordering)
    mode_col = int(ordering[mode])
    other_cols = [int(ordering[j]) for j in range(L) if j != mode]
    record_type = fiber_record_type(idxs, L, dims)
    if len(data) == 0:
        raise ValueError('Out-of-core MLSVD requires at least one nonzero tensor entry.')

    # Budget the private input copies, sorting workspace and the bounded output/gather buffers across all workers. 
    # Source mappings are released before sorting, so the permutation never causes random disk reads.
    memory_budget = int(psutil.virtual_memory().available * 0.4)
    source_bytes = data.dtype.itemsize + L*idxs.dtype.itemsize
    coord_dtype = record_type.fields['row'][0]
    bytes_per_record = max(48, source_bytes + record_type.itemsize + 8, record_type.itemsize + 24 + (L-1)*coord_dtype.itemsize)
    if memory_budget < bytes_per_record + 3*record_type.itemsize:
        raise MemoryError('Insufficient memory for external fiber sorting.')

    def run_plan(workers):
        share = memory_budget//workers
        # Keep up to 8 MiB for output, with room for the corresponding
        # coordinate and value gathers. Scale down at low available RAM.
        buffer_bytes = min(8*1024**2, max(record_type.itemsize, share//16))
        return max(1, (share-3*buffer_bytes)//bytes_per_record), buffer_bytes

    max_records, buffer_bytes = run_plan(1)
    workers = 1 if len(data) <= max_records else min(get_num_threads(), max(1, memory_budget//(1024**2)))
    chunk_size, buffer_bytes = run_plan(workers)
    chunk_size = min(len(data), chunk_size)
    n_runs = (len(data) + chunk_size - 1) // chunk_size

    def create_run(i):
        start = i * chunk_size
        stop = min(start + chunk_size, len(data))
        path = os.path.join(tempdir, 'run_' + str(i) + '.npy')
        with ExitStack() as stack:
            idx_source = sparse_norm_source(idxs, stack)
            data_source = sparse_norm_source(data, stack)
            with sparse_norm_block(idxs, idx_source, start, stop) as block:
                coords = np.array(block, dtype=coord_dtype, order='C', copy=True)
                del block
            with sparse_norm_block(data, data_source, start, stop) as block:
                values = np.array(block, dtype=np.float64, order='C', copy=True)
                del block
        return write_sorted_fiber_run(values, coords, mode_col, other_cols, record_type, path, buffer_bytes)

    if profile:
        t0 = time.time()
        print(f"    External fiber sort: {n_runs} runs | {workers} workers | {chunk_size:,} entries per run | "
              f"auxiliary memory budget: {memory_budget / 2**30:.3f} GiB | "
              f"{record_type.itemsize} bytes per record", flush=True)

    # Preserve the order of the runs regardless of worker completion order.
    # This also preserves the original stable ordering of equal fiber keys.
    if workers == 1:
        paths = [create_run(i) for i in range(n_runs)]
    else:
        with _ThreadPoolExecutor(max_workers=workers) as executor:
            paths = list(executor.map(create_run, range(n_runs)))

    if profile:
        print(f"    External fiber runs: {time.time()-t0:.3f} seconds", flush=True)
        t0 = time.time()

    round_index = 0
    while len(paths) > 1:
        fan_in, buffer_bytes = fiber_merge_plan(len(paths), record_type)
        if profile:
            print(f"    External fiber merge round {round_index+1}: {len(paths)} runs | "
                  f"fan-in: {fan_in} | buffers: {buffer_bytes / 2**20:.2f} MiB each | "
                  f"buffer budget: {(fan_in+1)*buffer_bytes / 2**20:.2f} MiB", flush=True)
        new_paths = []
        for start in range(0, len(paths), fan_in):
            sources = paths[start:start+fan_in]
            if len(sources) == 1:
                new_paths.append(sources[0])
                continue
            dst = os.path.join(tempdir, 'merge_{}_{}.npy'.format(round_index, start))
            merge_sorted_fibers(sources, dst, record_type, buffer_bytes)

            for path in sources:
                os.remove(path)
            new_paths.append(dst)

        paths = new_paths
        round_index += 1

    if profile:
        print(f"    External fiber merge: {time.time()-t0:.3f} seconds | {round_index} rounds", flush=True)

    try:
        return np.load(paths[0], mmap_mode='r')
    except:
        time.sleep(0.1)
        return np.load(paths[0], mmap_mode='r')


def sorted_fibers_in_memory(data, idxs, mode, ordering):
    """
    Sort sparse entries by fiber keys directly in RAM.

    Inputs
    ------
    data, idxs: arrays
        Sparse tensor values and zero-based coordinates.
    mode: int
        Logical mode whose fibers will be grouped.
    ordering: sequence of ints
        Physical index column corresponding to each logical mode.

    Outputs
    -------
    records: structured array
        Sorted entries with key (other modes), row and value fields.
    """

    L = len(ordering)
    mode_col = int(ordering[mode])
    other_cols = [int(ordering[j]) for j in range(L) if j != mode]
    record_type = np.dtype([('key', '<u8', (L-1,)), ('row', '<u8'), ('value', '<f8')])
    records = np.empty(len(data), dtype=record_type)
    records['key'] = idxs[:, other_cols]
    records['row'] = idxs[:, mode_col]
    records['value'] = data
    order = np.lexsort(tuple(records['key'][:, k] for k in range(L-2, -1, -1)))

    return records[order]


@njit
def active_fiber_rows(records, dim):
    """
    Identify rows containing nonzero entries in the unfolding.

    Inputs
    ------
    records: structured array or memmap
        Sparse entries sorted by fiber keys.
    dim: int
        Number of rows in the unfolding.

    Outputs
    -------
    active: 1-D bool array
        Mask of rows containing at least one stored entry.
    """

    active = np.zeros(dim, dtype=np.bool_)
    for i in range(len(records)):
        active[int(records[i]['row'])] = True

    return active


@njit(nogil=True)
def mark_active_fiber_rows(records, active):
    for i in range(len(records)):
        active[int(records[i]['row'])] = True


def active_fiber_rows_out_of_core(records, dim, block_size=1000000):
    """
    Identify active rows without touching the original full file mapping.
    """

    active = np.zeros(dim, dtype=np.bool_)
    block_size = min(block_size, max(1, (32*1024**2)//records.dtype.itemsize))
    with ExitStack() as stack:
        source = sparse_norm_source(records, stack)
        for start in range(0, len(records), block_size):
            stop = min(len(records), start+block_size)
            with sparse_norm_block(records, source, start, stop) as block:
                mark_active_fiber_rows(block, active)
                del block
    return active


@njit(parallel=True)
def gram_active_matmat(records, row_map, X):
    """
    Multiply the implicit Gram matrix of an unfolding by a dense matrix.

    Large problems are processed in parallel over disjoint blocks of columns of X. Each thread accumulates its
    corresponding columns of Y independently, avoiding race conditions and replication of the dense matrices.
    Small problems use the serial implementation to avoid parallelization overhead.

    Inputs
    ------
    records: structured array or memmap
        Sparse entries sorted by the coordinates of the other tensor modes.
    row_map: 1-D integer array
        Map from original unfolding rows to consecutive active-row indices.
    X: float 2-D array
        Matrix with one row per active unfolding row.

    Outputs
    -------
    Y: float 2-D array
        Product of the active Gram matrix and X, computed over the fibers
        without explicitly forming the Gram matrix or the unfolding.
    """

    width = X.shape[1]
    nthreads = get_num_threads()

    if len(records) < 100000 or width < 256 or nthreads <= 1:
        return gram_active_matmat_serial(records, row_map, X)

    Y = np.zeros(X.shape, dtype=np.float64)
    block_size = (width + nthreads - 1) // nthreads

    for t in prange(nthreads):
        first = t * block_size
        last = min(width, first + block_size)

        if first >= last:
            continue

        projection = np.zeros(last - first, dtype=np.float64)
        start = 0

        for end in range(1, len(records) + 1):
            different = end == len(records)
            if not different:
                for col in range(len(records[0]['key'])):
                    if records[end]['key'][col] != records[start]['key'][col]:
                        different = True
                        break
            if different:
                projection[:] = 0.0
                for j in range(start, end):
                    row = row_map[int(records[j]['row'])]
                    val = records[j]['value']
                    for c in range(first, last):
                        projection[c-first] += val * X[row, c]
                for j in range(start, end):
                    row = row_map[int(records[j]['row'])]
                    val = records[j]['value']
                    for c in range(first, last):
                        Y[row, c] += val * projection[c-first]
                start = end

    return Y


@njit
def gram_active_matmat_serial(records, row_map, X):
    """
    Multiply the implicit Gram matrix of an unfolding by a dense matrix.

    Inputs
    ------
    records: structured array or memmap
        Sparse entries sorted by the coordinates of the other tensor modes.
    row_map: 1-D integer array
        Map from original unfolding rows to consecutive active-row indices.
    X: float 2-D array
        Matrix with one row per active unfolding row.

    Outputs
    -------
    Y: float 2-D array
        Product of the active Gram matrix and X, computed over the fibers
        without explicitly forming the Gram matrix or the unfolding.
    """

    Y = np.zeros(X.shape, dtype=np.float64)
    if len(records) == 0:
        return Y
    projection = np.zeros(X.shape[1], dtype=np.float64)
    start = 0
    for end in range(1, len(records) + 1):
        different = end == len(records)
        if not different:
            for col in range(len(records[0]['key'])):
                if records[end]['key'][col] != records[start]['key'][col]:
                    different = True
                    break
        if different:
            projection[:] = 0.0
            for j in range(start, end):
                row = row_map[int(records[j]['row'])]
                val = records[j]['value']
                for c in range(X.shape[1]):
                    projection[c] += val * X[row, c]
            for j in range(start, end):
                row = row_map[int(records[j]['row'])]
                val = records[j]['value']
                for c in range(X.shape[1]):
                    Y[row, c] += val * projection[c]
            start = end
            
    return Y


def gram_active_matmat_csr(records, row_map, X):
    """
    Multiply the implicit Gram matrix by a dense matrix using bounded sparse fiber blocks.
    The two products are parallelized over fibers and active rows, respectively. The existing Gram multiplication
    is used for small problems or when the estimated workspace budget is insufficient.
    """

    if isinstance(records, np.memmap):
        return gram_active_matmat_out_of_core(records, row_map, X)

    nrows, width = X.shape
    if len(records) < 100000 or width < 256 or get_num_threads() <= 1:
        return gram_active_matmat(records, row_map, X)

    # Budget for the additional workspace, after accounting for the output matrix.
    memory_budget = int(max(0, psutil.virtual_memory().available - 8*nrows*width) * 0.1)
    budget = memory_budget - 32*(nrows+1)
    max_entries = min(200000, budget // 192)
    max_fibers = min(32768, max_entries, (budget - 96*max_entries) // (8*width+32))
    if max_entries < 1 or max_fibers < 1:
        return gram_active_matmat(records, row_map, X)

    Y = np.zeros(X.shape, dtype=np.float64)
    start = 0
    while start < len(records):
        end, nf = gram_block_end(records, start, max_fibers, max_entries)
        if end-start > max_entries:
            # A single fiber cannot be split without losing cross terms in the Gram product.
            gram_long_fiber(records, row_map, X, Y, start, end)
        else:
            fibers = gram_fiber_ids(records, start, end)
            rows = row_map[records['row'][start:end]]
            vals = records['value'][start:end]
            A = coo_matrix((vals, (rows, fibers)), shape=(nrows, nf)).tocsr()
            AT = A.T.tocsr()
            active = np.flatnonzero(np.diff(A.indptr))
            Z = gram_block_forward_in_memory(AT.indptr, AT.indices, AT.data, X)
            gram_block_backward(A.indptr, A.indices, A.data, active, Z, Y)
            del A, AT, active, Z, fibers, rows, vals
        start = end
        
    return Y


@njit
def gram_block_end(records, start, max_fibers, max_entries):
    last, count = start, 0
    for j in range(start+1, len(records)+1):
        different = j == len(records)
        if not different:
            for c in range(len(records[0]['key'])):
                if records[j]['key'][c] != records[j-1]['key'][c]:
                    different = True
                    break
        if different:
            if j-start > max_entries and count > 0:
                return last, count
            count += 1
            if count >= max_fibers or j-start >= max_entries:
                return j, count
            last = j
    return len(records), count


@njit
def gram_fiber_ids(records, start, end):
    ids = np.empty(end-start, dtype=np.int32)
    ids[0] = 0
    f = 0
    for j in range(start+1, end):
        for c in range(len(records[0]['key'])):
            if records[j]['key'][c] != records[j-1]['key'][c]:
                f += 1
                break
        ids[j-start] = f
    return ids


@njit(parallel=True)
def gram_block_forward_in_memory(ptr, idx, vals, X):
    Z = np.empty((len(ptr)-1, X.shape[1]), dtype=np.float64)
    for f in prange(len(ptr)-1):
        for c in range(X.shape[1]):
            Z[f, c] = 0.0
        for j in range(ptr[f], ptr[f+1]):
            row, val = idx[j], vals[j]
            for c in range(X.shape[1]):
                Z[f, c] += val * X[row, c]
    return Z



@njit(inline='always')
def gram_partition(ptr, target):
    """
    Find the first complete fiber starting at or after a given entry position.
    """

    lo, hi = 0, len(ptr)-1
    while lo < hi:
        mid = (lo+hi)//2
        if ptr[mid] < target:
            lo = mid+1
        else:
            hi = mid
    return lo


@njit(inline='always')
def gram_active_partition(ptr, active, target):
    """
    Find the first active row starting at or after a given entry position.
    """

    lo, hi = 0, len(active)
    while lo < hi:
        mid = (lo+hi)//2
        if ptr[active[mid]] < target:
            lo = mid+1
        else:
            hi = mid
    return lo


@njit(nogil=True, parallel=True, fastmath={'contract'})
def gram_block_forward(ptr, idx, vals, X):
    """
    Compute the projections of complete fibers onto X. Partition the fibers according to the number of entries,
    rather than the number of fibers, to balance the workload. The output is shared and each worker owns a disjoint
    set of rows. Allow fused multiply-add without reassociating the sums.
    """

    nf = len(ptr)-1
    n, width = len(idx), X.shape[1]
    Z = np.empty((nf, width), dtype=np.float64)
    workers = get_num_threads()

    for t in prange(workers):
        first = 0 if t == 0 else gram_partition(ptr, n*t//workers)
        last = nf if t == workers-1 else gram_partition(ptr, n*(t+1)//workers)
        for f in range(first, last):
            for c in range(width):
                Z[f, c] = 0.0
            for j in range(ptr[f], ptr[f+1]):
                row, val = idx[j], vals[j]
                for c in range(width):
                    Z[f, c] += val*X[row, c]

    return Z


@njit(parallel=True)
def gram_block_backward(ptr, idx, vals, active, Z, Y):
    for i in prange(len(active)):
        row = active[i]
        for j in range(ptr[row], ptr[row+1]):
            f, val = idx[j], vals[j]
            for c in range(Y.shape[1]):
                Y[row, c] += val * Z[f, c]


@njit
def gram_long_fiber(records, row_map, X, Y, start, end):
    projection = np.zeros(X.shape[1], dtype=np.float64)
    for j in range(start, end):
        row = row_map[int(records[j]['row'])]
        val = records[j]['value']
        for c in range(X.shape[1]):
            projection[c] += val * X[row, c]
    for j in range(start, end):
        row = row_map[int(records[j]['row'])]
        val = records[j]['value']
        for c in range(X.shape[1]):
            Y[row, c] += val * projection[c]
    return


@njit(inline='always')
def same_fiber_key(a, b):
    for j in range(len(a)):
        if a[j] != b[j]:
            return False
    return True


@njit(nogil=True)
def fiber_prefix_length(records, key):
    """Length of the initial run of a given key in a sorted block."""
    lo, hi = 0, len(records)
    while lo < hi:
        mid = (lo+hi)//2
        if same_fiber_key(records[mid]['key'], key):
            lo = mid+1
        else:
            hi = mid
    return lo


@njit(nogil=True)
def complete_fiber_prefix(records):
    """Exclude the fiber containing the final (lookahead) record."""
    key = records[-1]['key']
    lo, hi = 0, len(records)
    while lo < hi:
        mid = (lo+hi)//2
        if same_fiber_key(records[mid]['key'], key):
            hi = mid
        else:
            lo = mid+1
    return lo


@njit(nogil=True, parallel=True)
def gram_accumulate_columns(records, row_map, X, Y, workers):
    """Accumulate complete fibers into one shared output, partitioned by columns."""
    width = X.shape[1]
    block_size = (width+workers-1)//workers
    for t in prange(workers):
        first = t*block_size
        last = min(width, first+block_size)
        if first >= last:
            continue
        projection = np.empty(last-first, dtype=np.float64)
        start = 0
        for end in range(1, len(records)+1):
            if end == len(records) or not same_fiber_key(records[end]['key'], records[start]['key']):
                projection[:] = 0.0
                for j in range(start, end):
                    row = row_map[int(records[j]['row'])]
                    val = records[j]['value']
                    for c in range(first, last):
                        projection[c-first] += val*X[row, c]
                for j in range(start, end):
                    row = row_map[int(records[j]['row'])]
                    val = records[j]['value']
                    for c in range(first, last):
                        Y[row, c] += val*projection[c-first]
                start = end


@njit(nogil=True)
def gram_accumulate_serial(records, row_map, X, Y):
    """Accumulate complete fibers into an existing output without a second Y."""
    projection = np.empty(X.shape[1], dtype=np.float64)
    start = 0
    for end in range(1, len(records)+1):
        if end == len(records) or not same_fiber_key(records[end]['key'], records[start]['key']):
            projection[:] = 0.0
            for j in range(start, end):
                row = row_map[int(records[j]['row'])]
                val = records[j]['value']
                for c in range(X.shape[1]):
                    projection[c] += val*X[row, c]
            for j in range(start, end):
                row = row_map[int(records[j]['row'])]
                val = records[j]['value']
                for c in range(X.shape[1]):
                    Y[row, c] += val*projection[c]
            start = end


@njit(nogil=True)
def gram_block_structure(records, row_map, nrows, nf):
    """Build both traversal orders directly from sorted fibers, without COO copies."""
    n = len(records)
    rows = np.empty(n, dtype=np.int64)
    fibers = np.empty(n, dtype=np.int32)
    fptr = np.empty(nf+1, dtype=np.int32)
    rptr = np.zeros(nrows+1, dtype=np.int64)
    f = 0
    fptr[0] = 0
    for j in range(n):
        if j > 0 and not same_fiber_key(records[j]['key'], records[j-1]['key']):
            f += 1
            fptr[f] = j
        row = row_map[int(records[j]['row'])]
        rows[j] = row
        fibers[j] = f
        rptr[row+1] += 1
    fptr[nf] = n
    active = np.empty(min(n, nrows), dtype=np.int64)
    na = 0
    for r in range(nrows):
        if rptr[r+1] != 0:
            active[na] = r
            na += 1
        rptr[r+1] += rptr[r]
    cursor = rptr[:-1].copy()
    positions = np.empty(n, dtype=np.int32)
    for j in range(n):
        r = rows[j]
        positions[cursor[r]] = j
        cursor[r] += 1
    return rows, fibers, fptr, rptr, active[:na], positions


@njit(nogil=True, parallel=True, fastmath={'contract'})
def gram_block_backward_sorted(ptr, positions, fibers, vals, active, Z, Y):
    """
    Accumulate the projections into Y, distributing the work according to the number of entries in the active rows.
    Each row is updated by only one worker. Allow fused multiply-add without reassociating the sums.
    """

    n, width = len(positions), Y.shape[1]
    workers = get_num_threads()

    for t in prange(workers):
        first = 0 if t == 0 else gram_active_partition(ptr, active, n*t//workers)
        last = len(active) if t == workers-1 else gram_active_partition(ptr, active, n*(t+1)//workers)
        for i in range(first, last):
            row = active[i]
            for p in range(ptr[row], ptr[row+1]):
                j = positions[p]
                f, val = fibers[j], vals[j]
                for c in range(width):
                    Y[row, c] += val*Z[f, c]

@njit(nogil=True)
def gram_long_fiber_forward(records, row_map, X, projection):
    for j in range(len(records)):
        row = row_map[int(records[j]['row'])]
        val = records[j]['value']
        for c in range(X.shape[1]):
            projection[c] += val*X[row, c]


@njit(nogil=True)
def gram_long_fiber_backward(records, row_map, Y, projection):
    for j in range(len(records)):
        row = row_map[int(records[j]['row'])]
        val = records[j]['value']
        for c in range(Y.shape[1]):
            Y[row, c] += val*projection[c]


def gram_stream_long_fiber(records, source, start, block_size, row_map, X, Y, key):
    """Process a fiber larger than the mapping window in two bounded passes."""
    
    projection = np.zeros(X.shape[1], dtype=np.float64)
    end = start
    while end < len(records):
        stop = min(len(records), end+block_size)
        with sparse_norm_block(records, source, end, stop) as block:
            count = fiber_prefix_length(block, key)
            gram_long_fiber_forward(block[:count], row_map, X, projection)
            del block
        end += count
        if end < stop:
            break
    for pos in range(start, end, block_size):
        with sparse_norm_block(records, source, pos, min(end, pos+block_size)) as block:
            gram_long_fiber_backward(block, row_map, Y, projection)
            del block
    return end


def gram_active_matmat_out_of_core(records, row_map, X, block_size=1000000):
    """
    Multiply the implicit Gram matrix by X without accumulating resident file pages. Process complete fibers in 
    independent mapping windows. Oversized fibers use two bounded passes. Parallel forward and backward products share 
    X and Y.
    """

    nrows, width = X.shape
    workers = get_num_threads()
    
    # Allow for the dense output before budgeting the sparse workspace. The
    # mapping window is also part of the working set, not an extra unlimited cache.
    available = max(0, psutil.virtual_memory().available - 8*nrows*width)
    budget = min(256*1024**2, int(available*0.1))
    block_size = min(block_size, max(1, (budget//4)//records.dtype.itemsize))
    csr_budget = budget - (block_size+1)*records.dtype.itemsize - 24*(nrows+1)
    max_entries = min(block_size, max(0, csr_budget//64))

    max_fibers = min(65536, max_entries, max(0, (csr_budget-32*max_entries)//(8*width+16)))
    # Narrow products are often faster with a direct single pass: the
    # row/fiber indexing overhead of the parallel path can dominate.
    use_csr = (workers > 1 and width >= 24 and max_entries >= 4096 and max_fibers >= 64
               and min(max_entries, len(records))*width >= 1000000)
    Y = np.zeros(X.shape, dtype=np.float64)

    if len(records) == 0:
        return Y
    with ExitStack() as stack:
        source = sparse_norm_source(records, stack)
        start = 0
        while start < len(records):
            stop = min(len(records), start+block_size)
            with sparse_norm_block(records, source, start, min(len(records), stop+1)) as window:
                count = len(window) if stop == len(records) else complete_fiber_prefix(window)
                if count == 0:
                    key = window[0]['key'].copy()
                elif use_csr:
                    pos = 0
                    while pos < count:
                        end, nf = gram_block_end(window[:count], pos, max_fibers, max_entries)
                        if end-pos > max_entries:
                            gram_long_fiber(window, row_map, X, Y, pos, end)
                        else:
                            block = window[pos:end]
                            rows, fibers, fptr, rptr, active, positions = gram_block_structure(block, row_map, nrows, nf)
                            vals = block['value']
                            Z = gram_block_forward(fptr, rows, vals, X)
                            gram_block_backward_sorted(rptr, positions, fibers, vals, active, Z, Y)
                            del rows, fibers, fptr, rptr, active, positions, vals, Z, block
                        pos = end
                elif workers > 1 and width >= 64 and count*width >= 1000000:
                    gram_accumulate_columns(window[:count], row_map, X, Y, min(workers, width))
                else:
                    gram_accumulate_serial(window[:count], row_map, X, Y)
                del window
            if count:
                start += count
            else:
                start = gram_stream_long_fiber(records, source, start, block_size, row_map, X, Y, key)
    return Y
