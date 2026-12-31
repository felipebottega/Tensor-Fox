"""
Auxiliar Module
===============
This module is composed by minor functions, designed to work on very specific tasks. Some of them may be useful for the
user to use directly, but most of them are  just some piece of another (and more important) function.
""" 

# Python modules
import os
import sys
import psutil
from copy import deepcopy
import numpy as np
from numpy import diag, dot, argsort, array, asarray, size, inf, moveaxis, arange, ndarray, unique, uint64, log10
from numpy.linalg import norm, pinv
from numpy.random import randn, randint
import scipy.io
from sklearn.utils.extmath import randomized_svd as rand_svd
from itertools import product
from contextlib import ExitStack

# Default number of nonzero entries processed per block in out-of-core routines.
# Balances memory consumption against the overhead of reading and processing small blocks.
OUT_OF_CORE_CHUNK_SIZE = 1000000

# Tensor Fox modules
import TensorFox.Critical as crt
import TensorFox.Compression as cmpr
import TensorFox.MultilinearAlgebra as mlinalg
import TensorFox.TensorFox as tfx

warmed_orders = set()


def memory_usage():
    """
    Return the current resident memory usage of the process in GiB.
    """
    return psutil.Process().memory_info().rss / 2**30


def check_memory(required_bytes, operation):
    """
    Check whether the requested allocation exceeds the available physical memory.

    Parameters
    ----------
    required_bytes : int
        Required memory in bytes.

    operation : str
        Description of the operation requiring memory.

    Returns
    -------
    None
        Raises MemoryError if the available physical memory is insufficient.
    """

    available = psutil.virtual_memory().available

    if required_bytes > available:
        raise MemoryError(
            f'Insufficient memory for {operation}. '
            f'Required: {required_bytes/1024**3:.3f} GiB. '
            f'Available: {available/1024**3:.3f} GiB.'
        )


def consistency(R, dims, options):
    """ 
    This function checks the validity of rank and dimensions before anything is done in the program. 
    """

    L = len(dims)

    # Check if order is not higher than 12 or lower than 3.
    if L > 12 or L < 3:
        sys.exit('Tensor Fox does not work with tensors of order higher than 12 or lower than 3.')
        
    # Consistency of rank value.
    if (type(R) != int) or (R < 1):
        sys.exit('Rank must be a positive integer.')
        
    # Check if rank is well defined in the third order case.
    if L == 3:
        m, n, p = int(dims[0]), int(dims[1]), int(dims[2])
        if R > min(m*n, m*p, n*p):
            msg = 'Rank must satisfy 1 <= rank <= min(m*n, m*p, n*p) = ' + str(min(m*n, m*p, n*p)) + '.'
            sys.exit(msg)

    if options.symm:
        for i in range(L):
            for j in range(L):
                if dims[i] != dims[j]:
                    msg = 'Symmetric tensors must have equal dimensions.'
                    sys.exit(msg)

    if options.nonnegative and options.tol_mlsvd != -1:
        print('-> MLSVD compression may introduce negative entries in the reconstructed CPD factors, even when nonnegative=True.', file=sys.stderr, flush=True)

    if options.method != 'dGN' and options.method != 'als' and options.method != 'ttcpd':
        msg = "Wrong method name. Must be 'dGN', 'als' or 'ttcpd'."
        sys.exit(msg)

    if L not in warmed_orders:
        print('-> Tensor Fox uses Numba JIT compilation. Execution times may include compilation overhead. For benchmarking, run TensorFox.warmup(L) beforehand.', file=sys.stderr, flush=True)
        warmed_orders.add(L)

    if L > 3 and R > min(dims) and options.method == 'ttcpd':
        print("-> The CPD should not be computed with the Tensor Train method when the order is higher than 3 and the rank is greater than any dimension of the tensor.\n"
              "The computations can be slower and the program may not converge to a good solution.\n"
              "In this case it is recommended to use the parameter method='dGN' (within the class of options, see the cpd docstring).", 
              file=sys.stderr, flush=True)

    if options.display > 2 or options.display < -1:
        print('-> With display > 2 or display < -1 Tensor Fox will compute costly functions for diagnostic purposes.', file=sys.stderr, flush=True)

    if options.tol_mlsvd != -1 and options.svd_n_components is None:
        k = [min(int(d), max(1, int(max(L, log10(int(d)**2 * L)) * min(R, int(d)) / 2))) for d in dims]
        fallback_ranks, required_memory_gib = cmpr.memory_rank_heuristic(dims, R)
        if len(fallback_ranks) != 0:
            print(f"-> Using singular components {fallback_ranks} to fit the available memory. The original MLSVD rank heuristic {k} would require {required_memory_gib} GiB.", file=sys.stderr, flush=True)
        
    return


def tens2matlab(T, filename):
    """ 
    This function creates a matlab file containing the tensor T. The parameter filename should be a string. 
    Note that it is not necessary to include the extension of the file.
    """
    
    # Save the tensor in matlab format.
    scipy.io.savemat(filename + '.mat', {filename: T})
    
    return


def sort_dims(T):
    """
    Change the axis of T in decreasing order. This can speed up the mlsvd function. For memory-mapped sparse arrays, 
    only the dimensions are reordered, the MLSVD uses the returned ordering to read the coordinate columns in blocks 
    without copying idxs.
    """
    
    # Sparse tensor.
    if type(T) == list:
        data, idxs, dims = T
        out_of_core = isinstance(data, np.memmap) or isinstance(idxs, np.memmap)

        if not out_of_core:
            idxs = asarray(idxs, dtype=uint64)

        dims = array(dims)
        ordering = argsort(-dims)
        dims = tuple(dims[ordering])

        if not out_of_core and not np.array_equal(ordering, arange(len(dims))):
            idxs = idxs[:, ordering]

        T_sorted = [data, idxs, dims]
    
    # Dense tensor.
    else:    
        dims = array(T.shape)
        L = len(dims)
        ordering = argsort(-dims)
        T_sorted = moveaxis(T, ordering, arange(-L, 0))

    return T_sorted, ordering
        

def sparse_tensor_info(T):
    """
    Display basic information about a sparse tensor and whether its storage is memory mapped.

    Parameters
    ----------
    T : list
        Sparse tensor in the form [data, idxs, dims].
    """

    data, idxs, dims = T
    disk = isinstance(data, np.memmap) or isinstance(idxs, np.memmap)
    total = mlinalg.multiply_dims(int(d) for d in dims)
    sparsity = 100 * (1 - len(data) / total)
    print('Sparse tensor detected (' + ('out-of-core / memory-mapped' if disk else 'in-memory') + ')')
    print('    Order =', len(dims))
    print('    Dimensions =', tuple(map(int, dims)))
    print('    nnz =', len(data))
    print('    Sparsity level =', round(sparsity, 12), '%')
    print('    data dtype =', asarray(data).dtype, '| idxs dtype =', asarray(idxs).dtype)
    bytes_data = data.nbytes if hasattr(data, 'nbytes') else asarray(data).nbytes
    bytes_idxs = idxs.nbytes if hasattr(idxs, 'nbytes') else asarray(idxs).nbytes
    print('    Sparse arrays size = {:.3f} GiB'.format((bytes_data + bytes_idxs) / 1024**3))

    return


def sparse_norm_out_of_core(data, idxs, dims):
    """
    Compute the Frobenius norm of a sparse tensor stored on disk by processing its nonzero entries in blocks, without
    loading the entire tensor into RAM. Shared file mappings are opened and released independently for each block,
    so the original mapping does not accumulate resident pages during the scan.

    Parameters
    ----------
    data : 1-D float memmap
        Nonzero tensor values, with unique coordinates in idxs.

    idxs : 2-D integer memmap
        Nonzero coordinates, of shape (nnz, L); zero-based and with no duplicate rows.

    dims : list, tuple or array
        Tensor dimensions, with L entries.

    Returns
    -------
    Tsize : float
        Frobenius norm of the tensor, including its implicit zeros.
    """

    if np.ndim(data) != 1 or np.ndim(idxs) != 2 or idxs.shape != (len(data), len(dims)):
        raise ValueError('Expected data.shape=(nnz,) and idxs.shape=(nnz, L).')

    if asarray(data).dtype.kind != 'f' or asarray(idxs).dtype.kind not in 'iu':
        raise ValueError('data must be floating point and idxs must be integer arrays.')

    if any(int(d) <= 0 for d in dims):
        raise ValueError('All tensor dimensions must be positive.')

    Tsize = 0.0

    # Adapt the block size to the available memory and tensor order.
    memory_budget = int(psutil.virtual_memory().available * 0.1)
    bytes_per_entry = max(data.itemsize, len(dims) * idxs.itemsize) + 1
    m = max(1, memory_budget // (OUT_OF_CORE_CHUNK_SIZE * bytes_per_entry))
    chunk_size = m * OUT_OF_CORE_CHUNK_SIZE

    with ExitStack() as stack:
        data_source = crt.sparse_norm_source(data, stack)
        idxs_source = crt.sparse_norm_source(idxs, stack)

        for start in range(0, len(data), chunk_size):
            stop = min(start + chunk_size, len(data))

            with crt.sparse_norm_block(data, data_source, start, stop) as values:
                if not np.all(np.isfinite(values)):
                    raise ValueError('data must contain only finite numbers.')
                
                Tsize = np.sqrt(Tsize**2 + norm(values.astype(np.float64, copy=False))**2)
                del values

            with crt.sparse_norm_block(idxs, idxs_source, start, stop) as coordinates:
                for l, d in enumerate(dims):
                    column = coordinates[:, l]

                    if np.any(column >= int(d)) or (coordinates.dtype.kind == 'i' and np.any(column < 0)):
                        raise ValueError('Sparse tensor coordinates must be within dims.')

                    del column

                del coordinates

    if Tsize == 0.0:
        raise ValueError('Out-of-core sparse tensor must contain nonzero values.')
        
    release_cache(data, idxs)

    return Tsize


def sparse_residual_out_of_core(data, idxs, dims, Tsize, factors):
    """
    Compute the relative error between a sparse tensor and its CPD, including both zero and nonzero entries. The 
    computation is performed in blocks without explicitly storing the approximated tensor, allowing the original tensor 
    to be stored on disk.

    Parameters
    ----------
    data : 1-D float array
        Nonzero tensor values, possibly memory mapped.

    idxs : 2-D integer array
        Coordinates of the nonzero tensor entries.

    dims : list, tuple or array
        Tensor dimensions.

    Tsize : float
        Tsize = sparse_norm_out_of_core(data, idxs, dims)

    factors : list of 2-D arrays
        The factor matrices.

    Returns
    -------
    error : float
        Relative error of the CPD.
    """

    inner_product = 0.0

    # Adapt the block size to the available memory and tensor order.
    memory_budget = int(psutil.virtual_memory().available * 0.1)
    bytes_per_entry = data.itemsize + len(dims) * idxs.itemsize
    m = max(1, memory_budget // (OUT_OF_CORE_CHUNK_SIZE * bytes_per_entry))
    chunk_size = m * OUT_OF_CORE_CHUNK_SIZE

    with ExitStack() as stack:
        data_source = crt.sparse_norm_source(data, stack)
        idxs_source = crt.sparse_norm_source(idxs, stack)

        for start in range(0, len(data), chunk_size):
            stop = min(start + chunk_size, len(data))

            with crt.sparse_norm_block(data, data_source, start, stop) as values:
                with crt.sparse_norm_block(idxs, idxs_source, start, stop) as coordinates:
                    inner_product += crt.sparse_inner_product(values, coordinates, factors)
                    del coordinates, values

    gram = np.ones((factors[0].shape[1], factors[0].shape[1]))

    for W in factors:
        gram *= W.T @ W

    cpd_norm_squared = np.sum(gram)
    error = Tsize**2 + cpd_norm_squared - 2 * inner_product

    return np.sqrt(max(0.0, error)) / Tsize


def unsort_dims(factors, ordering):
    """
    Restore the original ordering of a list of objects associated with the tensor modes.
    """
    
    L = len(factors)
    new_factors = [[] for l in range(L)]
    for l in range(L):
        new_factors[ordering[l]] = factors[l]

    return new_factors


def output_info(relative_error, 
                step_sizes_main, step_sizes_refine, 
                errors_main, errors_refine, 
                improv_main, improv_refine, 
                gradients_main, gradients_refine, 
                stop_main, stop_refine, init_factors,
                options):
    """
    Constructs the class containing the information of all relevant outputs relative to the computation of a CPD.
    The relative error is computed by the caller.
    """

    if options.refine:
        num_steps = size(step_sizes_main) + size(step_sizes_refine)
    else:
        num_steps = size(step_sizes_main)

    rel_error = relative_error

    class output:
        def __init__(self):
            self.num_steps = num_steps
            self.rel_error = rel_error
            self.accuracy = max(0, 100*(1 - rel_error))
            self.step_sizes = [step_sizes_main, step_sizes_refine]
            self.errors = [errors_main, errors_refine]
            self.improv = [improv_main, improv_refine]
            self.gradients = [gradients_main, gradients_refine]
            self.stop = [stop_main, stop_refine]
            self.init_factors = init_factors
            self.core_shape = [f.shape[0] for f in init_factors]
            self.conditioning = options.conditioning
            self.options = options

        def stop_msg(self):
            # stop_main message
            print()
            print('Main stop:')
            if self.stop[0] == 0:
                print('0 - Relative error is small enough.')
            if self.stop[0] == 1:
                print('1 - Steps are small enough.')
            if self.stop[0] == 2:
                print('2 - Improvement in the relative error is small enough.')
            if self.stop[0] == 3:
                print('3 - Gradient is small enough.')
            if self.stop[0] == 4:
                print('4 - Average error increased.')
            if self.stop[0] == 5:
                print('5 - Limit of iterations was reached.')
            if self.stop[0] == 6:
                print('6 - dGN diverged.')
            if self.stop[0] == 7:
                print('7 - Average improvement is too small compared to the average error.')

            # stop_refine message
            print()
            print('Refinement stop:')
            if self.stop[1] == 0:
                print('0 - Relative error is small enough.')
            if self.stop[1] == 1:
                print('1 - Steps are small enough.')
            if self.stop[1] == 2:
                print('2 - Improvement in the relative error is small enough.')
            if self.stop[1] == 3:
                print('3 - Gradient is small enough.')
            if self.stop[1] == 4:
                print('4 - Average error increased.')
            if self.stop[1] == 5:
                print('5 - Limit of iterations was reached.')
            if self.stop[1] == 6:
                print('6 - dGN diverged.')
            if self.stop[1] == 7:
                print('7 - Average improvement is too small compared to the average error.')
            if self.stop[1] == 8:
                print('8 - No refinement was performed.')
           
            return ''

    output = output()

    return output


def make_final_outputs(num_steps, rel_error, accuracy, outputs, options):
    """
    Constructs the class containing the information of all relevant outputs relative to the computation of a high order
    CPD.
    """

    class temp_outputs:
        def __init__(self):
            self.num_steps = num_steps
            self.rel_error = rel_error
            self.accuracy = accuracy
            self.cpd_output = outputs
            self.options = options

    final_outputs = temp_outputs()
   
    return final_outputs


def make_options(options=None):
    """
    This function constructs the whole class of options based on the options the user requested. 
    This is the format read by the program.

    Some observations about the CG parameters:
        - inner_method is the name of the method used to compute each iteration, the choices are 'cg', 'cg_static',
          'als' and 'direct'.
        - cg_maxiter is the maximum number of iterations for 'cg_static'.
        - cg_factor is the multiplying factor for the 'cg' method.
        - cg_tol is the tolerance error to stop the iterations of the inner method.
    """

    if options is None:
        class options:
            pass

    # Initialize default options.
    class temp_options:
        def __init__(self):
            self.maxiter = 200  
            self.tol = 1e-16
            self.tol_step = 1e-6
            self.tol_improv = 1e-6
            self.tol_grad = 1e-6
            self.tol_jump = 10
            self.method = 'dGN'
            self.inner_method = 'cg'
            self.cg_maxiter = 100
            self.cg_factor = 1
            self.cg_tol = 1e-16
            self.bi_method_parameters = ['als', 500, 1e-6] 
            self.initialization = 'random'
            self.trunc_dims = 0
            self.mlsvd_method = 'seq'
            self.tol_mlsvd = 1e-16
            self.init_damp = 1
            self.refine = False
            self.symm = False
            self.nonnegative = False
            self.factors_norm = 0
            self.trials = 30
            self.display = 0
            self.profile = False
            self.epochs = 1
            self.svd_n_components = None
            self.mlsvd_shortcut = 'auto'
            self.out_of_core_tempdir = os.getcwd()
            self.conditioning = []
            self.num_threads = None
            self.small_cpd_threshold = 1000

    temp_options = temp_options()

    # User defined options.
    if 'maxiter' in dir(options):
        temp_options.maxiter = options.maxiter
    if 'tol' in dir(options):
        temp_options.tol = options.tol
    if 'tol_step' in dir(options):
        temp_options.tol_step = options.tol_step
    if 'tol_improv' in dir(options):
        temp_options.tol_improv = options.tol_improv
    if 'tol_grad' in dir(options):
        temp_options.tol_grad = options.tol_grad
    if 'tol_jump' in dir(options):
        temp_options.tol_jump = options.tol_jump
    if 'method' in dir(options):
        temp_options.method = options.method
        
    if 'inner_method' in dir(options):
        temp_options.inner_method = options.inner_method
    if 'cg_maxiter' in dir(options):
        temp_options.cg_maxiter = options.cg_maxiter
    if 'cg_factor' in dir(options):
        temp_options.cg_factor = options.cg_factor   
    if 'cg_tol' in dir(options):
        temp_options.cg_tol = options.cg_tol 

    if 'bi_method_parameters' in dir(options):
        temp_options.bi_method_parameters = list(options.bi_method_parameters)
    if 'bi_method' in dir(options):
        temp_options.bi_method_parameters[0] = options.bi_method
        # Set default maxiter for each possible algorithm (bicpd).
        if options.bi_method == 'cg':
            temp_options.bi_method_parameters[1] = 1
        elif options.bi_method == 'cg_static':
            temp_options.bi_method_parameters[1] = 100
        elif options.bi_method == 'als':
            temp_options.bi_method_parameters[1] = 500
        else:
            temp_options.bi_method_parameters[1] = 1
    if 'bi_method_maxiter' in dir(options):
        temp_options.bi_method_parameters[1] = options.bi_method_maxiter   
    if 'bi_method_tol' in dir(options):
        temp_options.bi_method_parameters[2] = options.bi_method_tol    
        
    if 'initialization' in dir(options):
        temp_options.initialization = options.initialization
    if 'trunc_dims' in dir(options):
        temp_options.trunc_dims = options.trunc_dims
    if 'mlsvd_method' in dir(options):
        temp_options.mlsvd_method = options.mlsvd_method
    if 'tol_mlsvd' in dir(options):
        temp_options.tol_mlsvd = options.tol_mlsvd
    if 'init_damp' in dir(options):
        temp_options.init_damp = options.init_damp
    if 'refine' in dir(options):
        temp_options.refine = options.refine
    if 'symm' in dir(options):
        temp_options.symm = options.symm
    if 'nonnegative' in dir(options):
        temp_options.nonnegative = options.nonnegative
    if 'factors_norm' in dir(options):
        temp_options.factors_norm = options.factors_norm
    if 'trials' in dir(options):
        temp_options.trials = options.trials
    if 'display' in dir(options):
        temp_options.display = options.display
    if 'profile' in dir(options):
        temp_options.profile = options.profile
    if 'epochs' in dir(options):
        temp_options.epochs = options.epochs
    if 'svd_n_components' in dir(options):
        temp_options.svd_n_components = options.svd_n_components
    if 'mlsvd_shortcut' in dir(options):
        shortcut = options.mlsvd_shortcut
        if isinstance(shortcut, (bool, np.bool_)):
            temp_options.mlsvd_shortcut = bool(shortcut)
        elif isinstance(shortcut, str) and shortcut == 'auto':
            temp_options.mlsvd_shortcut = 'auto'
        else:
            raise ValueError("mlsvd_shortcut must be True, False or 'auto'.")
    if 'conditioning' in dir(options):
        temp_options.conditioning = options.conditioning
    if 'out_of_core_tempdir' in dir(options):
        temp_options.out_of_core_tempdir = options.out_of_core_tempdir
    if 'num_threads' in dir(options):
        temp_options.num_threads = options.num_threads
    if 'small_cpd_threshold' in dir(options):
        temp_options.small_cpd_threshold = options.small_cpd_threshold
    
    return temp_options


def tt_core(V, dims, r1, r2, l):
    """
    Computes one core of the CPD Tensor Train (cpdtt) via truncated randomized SVD, using k >= r2 singular components 
    for improved accuracy and retaining only r2.
    """

    # Reshape the remaining tensor into a matrix.
    V = V.reshape(r1*dims[l], mlinalg.multiply_dims(dims[l+1:]), order='F')

    if l == 0:
        # Compute the leading left singular vectors via eigendecomposition
        # of the Gram matrix.
        _, U = np.linalg.eigh(V @ V.T)
        U = U[:, -r2:][:, ::-1].copy()

        # Propagate S @ V using the identity U.T @ V_original = S @ V.
        V = U.T @ V

    else:
        # Estimate the number of singular components using the MLSVD heuristic.
        L = len(dims)
        dim = min(V.shape)
        low_rank = min(r2, dim)
        n_components = min(dim, max(1, int(max(L, np.log10(dim*dim*L)) * low_rank / 2)))

        # Compute the randomized SVD.
        U, S, V = rand_svd(V, n_components, n_iter=0)

        # Retain the leading r2 components and propagate S @ V.
        U = U[:, :r2].copy()
        V = S[:r2, None] * V[:r2, :]

    # Reshape the left singular vectors into the current TT core.
    if l == 0:
        g = U.reshape(dims[l], r2, order='F') 
    else:
        g = U.reshape(r1, dims[l], r2, order='F')  
         
    return V, g


def tt_error(T, G, dims, L):
    """
    Given a tensor T and a computed CPD Tensor Train G = (G1,...,GL), this function computes the error between T and the 
    tensor associated to G.
    """

    if L == 3:
        G0, G1, G2 = G
        T_approx = crt.tt_error_order3(T, G0, G1, G2, dims, L)
    if L == 4:
        G0, G1, G2, G3 = G
        T_approx = crt.tt_error_order4(T, G0, G1, G2, G3, dims, L)
    if L == 5:
        G0, G1, G2, G3, G4 = G
        T_approx = crt.tt_error_order5(T, G0, G1, G2, G3, G4, dims, L)
    if L == 6:
        G0, G1, G2, G3, G4, G5 = G
        T_approx = crt.tt_error_order6(T, G0, G1, G2, G3, G4, G5, dims, L)
    if L == 7:
        G0, G1, G2, G3, G4, G5, G6 = G
        T_approx = crt.tt_error_order7(T, G0, G1, G2, G3, G4, G5, G6, dims, L)
    if L == 8:
        G0, G1, G2, G3, G4, G5, G6, G7 = G
        T_approx = crt.tt_error_order8(T, G0, G1, G2, G3, G4, G5, G6, G7, dims, L)
    if L == 9:
        G0, G1, G2, G3, G4, G5, G6, G7, G8 = G
        T_approx = crt.tt_error_order9(T, G0, G1, G2, G3, G4, G5, G6, G7, G8, dims, L)
    if L == 10:
        G0, G1, G2, G3, G4, G5, G6, G7, G8, G9 = G
        T_approx = crt.tt_error_order10(T, G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, dims, L)
    if L == 11:
        G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10 = G
        T_approx = crt.tt_error_order11(T, G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, dims, L)
    if L == 12:
        G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11 = G
        T_approx = crt.tt_error_order12(T, G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11, dims, L)

    error = norm(T - T_approx)/norm(T)
    return error


def cpd_cores(G, max_trials, epochs, R, display, options):
    """
    Routines to compute the cores of the CPD tensor train.
    """
    
    L = len(G)
    if options.initialization == 'smart':
        max_trials = 1
    
    # The number of epochs is increased in 1 if necessary to be odd.
    if epochs % 2 == 0:
        epochs += 1
    
    # List of CPDs.
    cpd_list = [l for l in range(L-2)]
    
    # Outputs is a list containing the output class of each CPD.
    outputs = [l for l in range(L-2)]
    
    if display < 0 and epochs > 1:
        print('Epoch ', 1)
        
    # Compute cpd of second core.
    best_error = inf
    for trial in range(max_trials):
        if display > 0:
            print()
            print('CPD 1')
        factors, output = tfx.tricpd(G[1], R, options)
        X, Y, Z = factors
        cond = np.linalg.cond(Z)

        if output.rel_error < best_error and cond < 1e12:
            best_output = output
            best_error = output.rel_error
            best_X, best_Y, best_Z = X, Y, Z
            if best_error < 1e-4:
                break       

    if best_error == inf:
        raise np.linalg.LinAlgError("No well-conditioned TT-CPD connection matrix was found after all trials.") 
                
    outputs[0] = best_output
    cpd_list[0] = [best_X, best_Y, best_Z]
        
    if display < 0:
        print('CPD 1 error =', best_error)

    low = 2
    upp = L - 2

    for epoch in range(epochs):
        
        if display < 0 < epoch:
            print()
            print('Epoch ', epoch+1)

        # Following the tensor train from G[1] to G[L-2].
        if epoch % 2 == 0:
            for l in range(low, L-1):
                best_error = inf
                fixed_X = pinv(best_Z.T)
                for trial in range(max_trials):
                    if display > 0:
                        print()
                        print('CPD', l)
                    X, Y, Z, output = tfx.bicpd(G[l], R, [fixed_X, 0], options)
                    cond = np.linalg.cond(Z)
                    
                    if output.rel_error < best_error and cond < 1e12:
                        best_output = output
                        best_error = output.rel_error
                        best_X, best_Y, best_Z = fixed_X, Y, Z
                        if best_error < 1e-4:
                            break

                if best_error == inf:
                    raise np.linalg.LinAlgError("No well-conditioned TT-CPD connection matrix was found after all trials.") 
                                
                if epoch == epochs-1:
                    outputs[l-1] = best_output
                    cpd_list[l-1] = [fixed_X, best_Y, best_Z]
                    
                if display < 0:
                    print('CPD', l, 'error =', best_error)

        # Following the tensor train backwards, from G[L-2] to G[L].
        else:
            # low and upp must be different for the third order case.
            if L == 3:
                low = 1
                upp = L - 1
            for l in reversed(range(1, upp)):
                best_error = inf
                fixed_Z = pinv(best_X.T)
                for trial in range(max_trials):
                    if display > 0:
                        print()
                        print('CPD', l)
                    X, Y, Z, output = tfx.bicpd(G[l], R, [fixed_Z, 2], options)
                    cond = np.linalg.cond(X)
                    
                    if output.rel_error < best_error and cond < 1e12:
                        best_output = output
                        best_error = output.rel_error
                        best_X, best_Y, best_Z = X, Y, fixed_Z
                        if best_error < 1e-4:
                            break

                if best_error == inf:
                    raise np.linalg.LinAlgError("No well-conditioned TT-CPD connection matrix was found after all trials.") 
                            
                if epoch == epochs-2:
                    outputs[l-1] = best_output
                    cpd_list[l-1] = [best_X, best_Y, fixed_Z]
                            
                if display < 0:
                    print('CPD', l, 'error =', best_error)
                   
    return cpd_list, outputs, best_Z


def gen_rand_tensor(dims, R, noise=0):
    """
    This function generates a random rank-R tensor T of shape (dims[0], dims[1], ..., dims[L-1]), where L is the order
    of T. Each factor matrix of T is a matrix of shape (dims[l], R) with its entries drawn from the standard Gaussian
    distribution (mean zero and variance one).
    Let W[l] be the l-th factor matrix of T, then T = (W[0], W[1], ..., W[L-1])*I, where I is a diagonal tensor of shape
    R x R x... x R (L times).

    Parameters
    ----------
    dims : tuple or list of ints
        The dimensions of the tensor

    R : int
        The rank of the tensor (must satisfy R < min(dims))

    noise : float
        Size of the noise added to the original tensor. Default is without noise.

    Returns
    -------
    T : float L-D array
        The tensor in coordinate format.

    T_noise : float L-D array
        Noisy tensor in coordinate format.

    orig_factors : list
        List of the factor matrices of T. We have that orig_factors[l] = W[l], as described above.
    """

    L = len(dims)
    orig_factors = []

    for l in range(L):
        M = randn(dims[l], R)
        orig_factors.append(M)

    T = tfx.cnv.cpd2tens(orig_factors)
    
    if noise != 0:
        E = noise * randn(*dims)
        T_noise = T + E
        return T, T_noise, orig_factors
    
    else:
        return T, orig_factors


def gen_rand_sparse_tensor(dims, R, nnz):
    """
    This function generates a sparse random rank-R tensor T of shape (dims[0], dims[1], ..., dims[L-1]), where L is the
    order of T. Each factor matrix of T is a sparse matrix of shape (dims[l], R) such that its entries are drawn from 
    the standard Gaussian distribution (mean zero and variance one). The sparse representation of the factors matrices
    (orig_factors) is given by a dictionary where the keys are the coordinates associated to the nonzero values of the 
    matrix. T is given in the sparse format [data, idxs, dims] as described in the cpd function.

    Parameters
    ----------
    dims : tuple or list of ints
        The dimensions of the tensor

    R : int
        The rank of the tensor (must satisfy R < min(dims))

    nnz : int
        Number of nonzero entries of each factor matrix. Usually the tensor will have more nonzero entries.

    Returns
    -------
    data : float 1-D array
        data[i] is the nonzero value of the tensor at index idxs[i, :].

    idxs : int 2-D array
        Let nnz be the number of nonzero entries of the tensor. Then idxs is an array
        of shape (nnz, L) such that idxs[i, :] is the index of the i-th nonzero entry.

    dims : list or tuple
        The dimensions (shape) of the tensor.

    orig_factors : list
        List of the factor matrices of the tensor. Each matrix is sparse and defined by a dictionary such that each key
        is a tuple with a nonzero coordinate and the corresponding value is the nonzero value of the matrix. Along with
        the dictionary there is a tuple with the dimensions of the matrix.
    """

    L = len(dims)

    # Generate factors.
    orig_factors = []
    for l in range(L):
        # Create the nonzero values of each factor.
        data = randn(nnz)

        # Create indexes.
        rows = randint(0, dims[l], size=nnz)
        cols = randint(0, R, size=nnz)
        idxs = array([[rows[i], cols[i]] for i in range(nnz)])

        # Remove duplicates and update data accordingly.
        idxs = unique(idxs, axis=0)
        data = data[:idxs.shape[0]]

        # Define sparse factors.
        orig_factors.append({tuple(idxs[i, :]): d for i, d in enumerate(data)})

    # Define sparse representation of the tensor in the format data, idxs, dims.
    idxs = []
    for l in range(L):
        idxs.append([])
        for idx in orig_factors[l].keys():
            idxs[l].append(idx[0])

    idxs = list(set(product(*(idx for idx in idxs))))
    
    data = []
    for j in idxs:
        tmp = 0
        for r in range(R):
            p = 1
            for l in range(L):
                if (j[l], r) in orig_factors[l].keys():
                    p *= orig_factors[l][j[l], r]
                else:
                    p = 0
                    break
            tmp += p
        data.append(tmp)
        
    # Examine the values to remove possible remaining zeros.
    for i in reversed(range(len(data))):
        if data[i] == 0:
            del data[i]
            del idxs[i]    

    return array(data), array(idxs), array(dims), orig_factors
    
    
def sparse2txt(idxs, data, filename, start=1):
    """
    Converts a sparse tensor in text format and saves it. The format is such that
    each row contains a sequence of the index values and the tensor value.
    
    Parameters
    ----------
    idxs, data : float 1-D arrays
        The same arrays of the sparse tensor used in Tensor Fox.

    filename : str
        The name of the text file where the tensor wil be saved.

    start : int
        In Tensor Fox the indexes starts at zero, but the same may not be true for
        other applications where the text file will be used. This parameter is a
        value to be added on the indexes.
    """
    
    with open(filename, 'w') as f:
        for i, d in zip(idxs, data):
            i = i + start
            line = ''.join([f'{x} ' for x in (i + 1)]) + str(d) + '\n'
            f.write(line)
            
    return


def close_owned_maps(sparse_tensor, owned):
    """
    Close memory maps created by the file-based sparse tensor loaders.

    Parameters
    ----------
    sparse_tensor : list or None
        Tensor values, coordinates and dimensions returned by a loader.

    owned : sequence of ints
        Positions of arrays owned by the temporary-file wrapper. Maps
        provided directly by the user are not closed.
    """

    if sparse_tensor is None:
        return
    for i in owned:
        item = sparse_tensor[i]
        if isinstance(item, np.memmap):
            mmap = getattr(item, '_mmap', None)
            if mmap is not None and not mmap.closed:
                mmap.close()

    return


def release_cache(data, idxs):
    """
    Request the release of cached file pages associated with memory-mapped arrays on systems supporting POSIX file advice.
    """
        
    # Release cached file pages before allocating the dense core tensor.
    if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
        for A in (data, idxs):
            if isinstance(A, np.memmap) and A.filename is not None:
                try:
                    with open(A.filename, 'rb') as f:
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass

    return
