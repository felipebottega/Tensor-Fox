"""
General Description
===================
Tensor Fox is a vast library of routines related to tensor problems. Since most tensor problems fall in the category
of NP-hard problems, a great effort was made to make this library as efficient as possible. Some relevant routines and
features of Tensor Fox are the following:
 
- Canonical polyadic decomposition (CPD)
 
- Multilinear singular value decomposition (MLSVD)
 
- Multilinear rank
 
- Rank estimate
 
- Rank related statistics, including histograms
 
- Rank related information about tensors and tensor spaces
 
- CPD tensor train
 
- High performance with parallelism

References
==========

- C. J. Hillar, and L.-H. Lim. Most tensor problems are NP-hard, Journal of the ACM, 60(6):45:1-45:39, November 2013.
  ISSN 0004-5411. doi: 10.1145/2512329.

- T. G. Kolda and B. W. Bader, Tensor Decompositions and Applications, SIAM Review, 51:3, in press (2009).

- P. Comon, X. Luciani, and A. L. F. de Almeida, Tensor Decompositions, Alternating Least Squares and other Tales,
  Journal of Chemometrics, Wiley, 2009.
"""

# Python modules
import numpy as np
from numpy import inf, dot, empty, array, nanargmin, log10, arange, ndarray, uint64, float64
from numpy.linalg import norm
import sys
import os
import tempfile
import time
from copy import deepcopy
from decimal import Decimal
from types import SimpleNamespace
from contextlib import redirect_stdout
import matplotlib.pyplot as plt
import numba
import warnings

# Tensor Fox modules
from TensorFox.Alternating_Least_Squares import *
from TensorFox.Auxiliar import *
from TensorFox.Compression import *
from TensorFox.Conversion import *
from TensorFox.Critical import *
from TensorFox.Display import *
from TensorFox.GaussNewton import *
from TensorFox.Initialization import *
from TensorFox.MultilinearAlgebra import *


NumbaDeprecationWarning = numba.errors.NumbaDeprecationWarning
NumbaPendingDeprecationWarning = numba.errors.NumbaPendingDeprecationWarning
NumbaPerformanceWarning = numba.errors.NumbaPerformanceWarning
warnings.simplefilter('ignore', category=NumbaDeprecationWarning)
warnings.simplefilter('ignore', category=NumbaPendingDeprecationWarning)
warnings.simplefilter('ignore', category=NumbaPerformanceWarning)
warnings.simplefilter("ignore", RuntimeWarning)


def cpd(T, R, options=None):
    """
    Given a tensor T and a rank R, this function computes an approximated CPD of T with rank r. The factors matrices are
    given in the form of a list [W^(1),...,W^(L)]. They are such that sum_(r=1)^R W[:,r]^(1) ⊗ ... ⊗ W[:,r]^(L) is an
    approximation for T, where W[:,r]^(l) denotes the r-th column of W^(l). The same goes for the other factor matrices.

    Parameters
    ----------
    T : float array or list
        Objective tensor of order L. The following input formats are supported:

        - Dense tensor: T is a multidimensional NumPy array containing all entries of the tensor. The dense MLSVD 
          is used.

          .. code-block:: python

             cpd(T, R, options)

        - Sparse tensor in memory: T = [data, idxs, dims], where data is a 1-D array of nonzero values, idxs is a 
          2-D array of zero-based integer coordinates with shape (nnz, L), and dims is a list, tuple or array 
          containing the dimensions of the tensor. Each row idxs[i] contains the coordinates of the entry data[i].
          The in-memory sparse MLSVD is used.

          .. code-block:: python

             cpd([data, idxs, dims], R, options)

        - Sparse tensor in memory-mapped arrays: same format as above, but data and idxs are opened with mmap_mode='r'.
          The out-of-core MLSVD is used, allowing tensors larger than RAM to be processed. The same memory-mapped 
          arrays can be reused for multiple CPD computations.

          .. code-block:: python

             data = np.load('data.npy', mmap_mode='r')
             idxs = np.load('idxs.npy', mmap_mode='r')
             cpd([data, idxs, dims], R, options)

        - Sparse tensor in separate binary files: data, idxs and dims are stored in NumPy .npy files following the same 
          format described above. The files are automatically memory-mapped and the out-of-core MLSVD is used.

          .. code-block:: python

             cpd(['data.npy', 'idxs.npy', 'dims.npy'], R, options)

        - Sparse tensor in separate text files: the data file contains one value per line, the idxs file contains 
          L zero-based integer coordinates per line, and the dims file contains L whitespace-separated positive 
          integers. No header is needed. The files are automatically converted to temporary binary files and the 
          out-of-core MLSVD is used. Text conversion can be time-consuming for large tensors.

          .. code-block:: python

             cpd(['data.txt', 'idxs.txt', 'dims.txt'], R, options)

        - Sparse tensor in a single coordinate-value array: T = [data, dims, flag], where data is a NumPy array with 
          shape (nnz, L+1). The first L columns contain the coordinates and the last column contains the corresponding 
          values. Set flag=True for coordinates starting at index 1 and flag=False for coordinates starting at index 0. 
          The array is quickly converted to the standard sparse format through vectorized array operations and the 
          in-memory sparse MLSVD is used.

          .. code-block:: python

             cpd([data, dims, True], R, options)

        - Sparse tensor in a single coordinate-value binary file: same coordinate-value format as above, but data is 
          stored in a NumPy .npy file. The file is automatically converted to the standard sparse format on disk and the
          out-of-core MLSVD is used. Binary conversion is considerably faster than text conversion. The flag is the same
          as explained above.

          .. code-block:: python

             cpd(['tensor.npy', dims, True], R, options)

        - Sparse tensor in a single coordinate-value text file: same coordinate-value format as above, but each row is 
          stored as a line of whitespace-separated numbers. This includes the .tns format used by FROSTT, which uses 
          one-based coordinates. The file is automatically converted to the standard sparse format on disk and the 
          out-of-core MLSVD is used. For large tensors, conversion may take longer than the CPD itself.

          .. code-block:: python

             cpd(['tensor.tns', dims, True], R, options)

        In all sparse formats, dims can be provided directly as a list, tuple or array, or as a .npy or text file. File 
        paths can be given as strings or Path objects. Text files are not restricted to any particular filename 
        extension. In the standard sparse format [data, idxs, dims], binary files, text files and arrays can be 
        combined. The out-of-core MLSVD is used whenever data or idxs is provided as a file or memory-mapped array. A 
        memory-mapped coordinate-value array also uses the out-of-core approach.

        Coordinates must be unique and values must be finite. For out-of-core computations, sufficient disk space must 
        be available for external sorting by fibers and any required file conversion. The dense compressed core and the 
        compression matrices U must fit in RAM. Temporary files created by the computation are automatically deleted 
        afterward.

    R : int
        The desired rank of the approximating tensor.

    options : class, optional
        Options object. The following attributes are supported:

        - **method** (str)

          By default Tensor Fox uses method='dGN', which means the program will use the damped Gauss-Newton method.
          For higher order tensors a interesting method to try is the Tensor Train CPD method ('ttcpd'). Is is also
          possible to set method='ttcpd' for third order tensors, then the program uses the Tensor Train CPD for a
          third order tensor. Other possibilitie is method='als' (Alternating Least Squares).

        - **maxiter** (int)

          Number of maximum iterations allowed for the dGN function. Default is 200.

        - **tol, tol_step, tol_improv, tol_grad** (float)

          Tolerance criterion to stop the iteration process of the dGN function. Let T^(k) be the approximation at
          the k-th iteration, with corresponding CPD w^(k) in vectorized form. The program stops if

          1. ‖T - T^(k)‖ / ‖T‖ < tol

          2. ‖ w^(k-1) - w^(k) ‖ < tol_step

          3. │ ‖T - T^(k-1)‖ / ‖T‖ - ‖T - T^(k)‖ / ‖T‖ │ < tol_improv

          4. ‖ grad F(w^(k)) ‖ < tol_grad, where F(w^(k)) = 1/2 ‖T - T^(k)‖^2

        - **tol_jump** (float)

          Let eps be the relative error at some iteration and eps_new be the next error. Before accepting the step
          associated to this error, the program verifies if it satisfies the condition eps_new <=  tol_jump * eps. If
          this condition is not met, the step is discarded and the dogleg method is used to compute the next step. The
          default is tol_jump = 10.

        - **inner_method, cg_tol, cg_maxiter, cg_factor** (str (or list), float, int and float, respectively)

          At each step of the dGN method the program needs to solve an equation. To solve this equation the user can
          use the conjugate gradient with inner_method='cg' (default) or a direct method using matrix factorization
          with inner_method='direct'. Other possibilities are inner_method='cg_static' and inner_method='als'. The
          difference between static and non-static cg versions are the way the program deals with the maximum number
          of iterations.
          The static algorithm have a certain maximum number of iterations cg_maxiter fixed during all the program.
          The non-static versions uses the parameter cg_factor to control the number of iterations in a different way.
          If the program is at the k-th iteration of the dGN, then the maximum number of iterations permitted for the
          cg method is 1 + int( cg_factor * randint( 1 + k^(0.4), 2 + k^(0.9) ) ). This strange interval of random
          integers were obtained after a lot of tests, a lot! This seems to be a robust choice, but since we can't be
          right all the time, the parameter cg_factor comes to the rescue. Finally, the parameter cg_tol, as the name
          suggests, is the tolerance parameter for the cg method. The cg iterations stops when the (absolute) residual
          is less than cg_tol.
          We remark that it is also possible a list to the parameter inner_method. The list should be a sequence of
          the inner method described here. The the program will use the prescribed sequence given by the user.

        - **bi_parameters** (list)

          When computing the CPD with the Tensor Train method, several thir order CPDs must be computed. The first CPD
          can be computed as any CPD, but the other always depends on some previous computed factor, which is always
          used to fix one factor of the next CPD. This means each CPD, except the first, is actually only computing
          two factors, so there is a difference in how the program computes the first CPD and the remaining ones.
          The previous parameters are used for the first CPD and the parameters, and the parameters
          bi_parameters=[bi_method, bi_method_maxiter, bi_method_tol] are used for all the remaining CPD. They work
          similarly as the parameters method, maxiter and tol, respectively.
          Defaults are bi_method='als', bi_maxiter=500, bi_tol=1e-6. Is is also possible to use bi_method='cg',
          'cg_static' or 'direct'. In all these cases the method dGN will be called with the requested inner method.

        - **initialization** (string or list)

          This function generates a starting point to begin the iterations. There are four options:

          1. list: the user may give a list with the factor matrices in the original space to be used as starting point.

          2. 'random': the entries the factor matrices are generated by the normal distribution with mean 0 and
             variance 1. This is the default option.

          3. 'smart_random': generates a random starting point with a method based on the MLSVD which always
             guarantee a small relative error. Check the function 'smart_random' for more details about this method.

          4. 'smart': works similar as the smart_random method, but this one is deterministic and generates the
             best rank-R approximation based on the MLSVD.

        - **mlsvd_method** (str)

          The possibilities are 'seq' (default), 'classic', 'sparse'. We describe then briefly below:

          1. 'seq': Sequentially truncated method, based on N. Vannieuwenhoven, R. Vandebril, and K. Meerbergen,
             A new truncation strategy for the higher-order singular value decomposition, SIAM J. Sci. Comput. 34
             (2012), no. 2, A1027-A1052. This is the default method.

          2. The naive method, with amount to compute the SVD of all unfoldings.

          3. The sparse method computes the SVDs of the unfoldings times their transposes. This is well suited for
             sparse matrices.

        - **tol_mlsvd** (float)

          Tolerance criterion for the truncation. The idea is to obtain a truncation (U_1,...,U_L)*S such that
          ‖T - (U_1,...,U_L)*S‖ / ‖T‖ < tol_mlsvd. Default is 1e-16. If tol_mlsvd = -1 the program uses the original
          tensor, so the computation of the MLSVD is not performed.

        - **trunc_dims** (0 or list of ints)

          force the compressed tensor (that is, the core tensor of the MLSVD) to have a specified shape. Consider a
          third order tensor T of shape (m, n, p). If trunc_dims is not 0, then it should be a list withthree integers
          [R1,R2,R3] such that 1 <= R1 <= m, 1 <= R2 <= n, 1 <= R3 <= p. The compressed tensor will have dimensions
          (R1,R2,R3). Default is 0, which means 'automatic' truncation (recommended).

        - **init_damp** (float)

          To solve the equation associated to each iteration of the dGN method (only valid when using conjugate
          gradient) we need to deal with the lack of full rank we introduce regularization. Thus obtaining the new
          set of equations (J^T * J +  mu * D) * x = J^T * b, where mu > 0 is the damping parameter and D is a
          diagonal matrix. At each iteration the damping parameter is updated following a certain rule, and the user
          doesn't have influence over this. On the other hand, the user can choose the initial damping parameter
          factor. More precisely, the first damping parameter is mu = init_damp * E[T], where init_damp is the damping
          parameter factor and E[T] is the mean of the values of T (if there is compression, S is used instead of T).
          The default value used is init_damp=1.
          Experience shows that this value has little influence on the overall process, but sometimes it has a
          noticeable influence, so be aware of that. Finally, we remark that it is possible to pass this parameter as
          a list of values, such that init_damp[k] will be the damping parameter used at k-th iteration.

        - **refine** (bool)

          If True, after the dGN iterations the program uses the solution to repeat the dGN over the original space
          using the solution as starting point. Default is False.

        - **symm** (bool)

          The user should set symm to True if the objective tensor is symmetric, otherwise symm is False. Default is
          False.

        - **factors_norm** (float)

          This parameter is used to fix the norm of the factor matrices of the CPD. Suppose T is a third tensor and
          X^(k), Y^(k), Z^(k) the approximated CPD at iteration k. If one set factors_norm=2, for example, then
          ‖X^(k)‖ = ‖Y^(k)‖ = ‖Z^(k)‖ = 2 for all k.

        - **trials** (int)

          This parameter is only used for tensor with order higher than 3. The computation of the tensor train CPD
          requires the computation of several CPD of third order tensors. If only one of these CPD's is of low
          quality (divergence or local minimum) then all effort is in vain. One work around is to compute several
          CPD'd and keep the best, for third order tensor. The parameter trials defines the maximum number of
          times we repeat the computation of each third order CPD. These trials stops when the relative error is
          less than 1e-4 or when the maximum number of trials is reached. Default is trials=30.

        - **display** (-2, -1, 0, 1, 2, 3 or 4)

          This options is used to control how information about the computations are displayed on the screen. The
          possible values are -1, 0, 1 (default), 2, 3, 4. Notice that display=3 makes the overall running time large
          since it will force the program to show intermediate errors which are computationally costly. -1 is a
          special option for displaying minimal relevant information for tensors with order higher then 3. We
          summarize the display options below.

          - ``-2``: display same as options -1 plus the Tensor Train error

          - ``-1``: display only the errors of each CPD computation and the final relevant information

          - ``0``: no information is printed

          - ``1``: partial information is printed

          - ``2``: full information is printed

          - ``3``: full information + errors of truncation and starting point are printed

          - ``4``: almost equal to display = 3 but now there are more digits displayed on the screen (display = 3 is a
            "cleaner" version of display = 4, with less information).

        - **epochs** (int)

          Number of Tensor Train CPD cycles. Use only for tensor with order higher than 3. Default is epochs=1.

        - **svd_n_components** (int)

          Number of singular values and vectors to compute per mode during the randomized SVD. When None (default),
          both dense and sparse tensors use int(max(L, log10(dims[l]**2 * L)) * min(R, dims[l]) / 2), clipped to the
          interval [1, dims[l]], where L is the tensor order, R is the requested CP rank, and dims[l] is the mode
          dimension. An explicitly specified value overrides the default heuristic. The subsequent MLSVD truncation
          may retain fewer components, depending on tol_mlsvd. More components can preserve more information, but
          increase computational cost and memory use.

        - **out_of_core_tempdir** (str or None)

          Directory for external-sort temporary files; it must have ample free disk space.
          Default is the current working directory.

        - **conditioning** (list)

          Save condition numbers of intermediate matrices in the CG method. Only for display = 4 and it is not applied
          to the refine stage, since these are heavy computations.

        - **num_threads** (int or None)

          Number of threads used by Numba. When None (default), the program uses the maximum number of threads
          allowed by Numba, minus two for sparse tensors, with a minimum of one thread.

        - **small_cpd_threshold** (int)

          If R * sum(dims) <= small_cpd_threshold for the tensor passed to dGN, tol is set to 1e-16 and tol_step, 
          tol_improv and tol_grad to 0. Default is 1000. Set to 0 to disable this heuristic.

        It is not necessary to create 'options' with all parameters described above. Any missing parameter is assigned to
        its default value automatically. For a tutorial about the options, check the Tensor Fox tutorial at

        https://github.com/felipebottega/Tensor-Fox/tree/master/tutorial
    

    Returns
    -------
    factors : list of float 2D arrays with shape (dims[i], R) each
        The factors matrices which corresponds to an approximate CPD for T.

    final_outputs : list of classes
        Each tricpd and bicpd call gives a output class with all sort of information about the computations. The list 
        'final_outputs' contains all these classes.
    """ 

    # Set options.
    options = make_options(options)
    profile = options.profile
    method = options.method
    display = options.display
    tol_mlsvd = options.tol_mlsvd
    num_threads = options.num_threads

    # Coordinate-value input [data, dims, flag] is converted to the standard sparse format.
    if type(T) == list and len(T) == 3 and isinstance(T[2], (bool, np.bool_)):
        source = T[0]
        if isinstance(source, (str, os.PathLike, np.memmap)):
            tempdir = options.out_of_core_tempdir
            with tempfile.TemporaryDirectory(dir=tempdir, prefix='tensorfox_text_') as directory:
                sparse_tensor = None
                try:
                    if profile:
                        start = time.time()
                    sparse_tensor = load_sparse_coordinate_data(T, directory)
                    if profile:
                        end = time.time()
                        print(f"    [profile] Sparse format conversion: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")
                    return cpd(sparse_tensor, R, options)
                finally:
                    close_owned_maps(sparse_tensor, (0, 1))
        return cpd(load_sparse_coordinate_data(T), R, options)

    # File-based standard sparse tensors use the existing out-of-core path.
    if type(T) == list and any(isinstance(item, (str, os.PathLike)) for item in T):
        tempdir = options.out_of_core_tempdir
        with tempfile.TemporaryDirectory(dir=tempdir, prefix='tensorfox_text_') as directory:
            sparse_tensor = None
            try:
                if profile:
                    start = time.time()
                sparse_tensor = load_sparse_files(T, directory)
                if profile:
                    end = time.time()
                    print(f"    [profile] Load out-of-core files: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")
                return cpd(sparse_tensor, R, options)
            finally:
                close_owned_maps(sparse_tensor, [i for i in (0, 1) if isinstance(T[i], (str, os.PathLike))])

    # INITIAL PREPARATIONS

    # Extract the dimensions, test consistency and check if T is a third order tensor.
    if type(T) == list:
        _, _, dims_orig = T
        numba.set_num_threads(max(1, int(numba.config.NUMBA_NUM_THREADS - 2)) if num_threads is None else num_threads)
    else:
        dims_orig = T.shape
        numba.set_num_threads(numba.config.NUMBA_NUM_THREADS if num_threads is None else num_threads)
    L = len(dims_orig)
    
    if type(tol_mlsvd) == list:
        if L > 3:
            tol_mlsvd = tol_mlsvd[0]
        else:
            tol_mlsvd = tol_mlsvd[1]
                   
    # Test consistency of dimensions and rank.
    if profile:
        start = time.time()
    consistency(R, dims_orig, options)
    if profile:
        end = time.time()
        print(f"    [profile] CPD consistency check: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")


    # DGN AND ALS METHODS GO TO ANOTHER FUNCTION
        
    # Verify method.
    if method == 'dGN' or method == 'als':
        factors, output = tricpd(T, R, options)
        return factors, output 


    # TTCPD GOES HERE    
        
    # Verify if T is sparse, in which case it will be given as a list with the data.
    if profile:
        start = time.time()
    if type(T) == list:
        T_orig = T
        data_orig, idxs_orig, dims_orig = T_orig
        out_of_core = isinstance(data_orig, np.memmap) or isinstance(idxs_orig, np.memmap)
        if not out_of_core:
            data_orig = array(data_orig, dtype=float64)
            idxs_orig = array(idxs_orig, dtype=uint64)
        dims_orig = array(dims_orig)
        if display != 0:
            sparse_tensor_info(T_orig)
    
    # Change ordering of indexes to speed-up MLSVD.
    T, ordering = sort_dims(T)
    
    if type(T) == list:
        Tsize = sparse_norm_out_of_core(data_orig, idxs_orig, dims_orig) if out_of_core else norm(T[0])
        dims = T[2]
        # Compression is mandatory for sparse tensors. If the user requests tol_mlsvd = -1, the tolerance is set to the 
        # default value of 1e-16.
        if tol_mlsvd == -1:
            print('Executing sparse MLSVD with tol_mlsvd = 1e-16.')
            options.tol_mlsvd = 1e-16
            tol_mlsvd = 1e-16
    else:
        Tsize = norm(T)
        dims = T.shape   
    if profile:
        end = time.time()
        print(f"    [profile] CPD tensor preparation: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")

    # COMPRESSION STAGE

    if display != 0:
        print('-----------------------------------------------------------------------------------------------')
        print('Computing MLSVD')

    # Compute compressed version of T with the MLSVD. We have that T = (U_1,...,U_L)*S.
    if display > 2 or display < -1:
        S, U, T1, sigmas, best_error = mlsvd(T, Tsize, R, options, ordering=ordering)
    else: 
        S, U, T1, sigmas, _ = mlsvd(T, Tsize, R, options, ordering=ordering)

    if display != 0:
        if multiply_dims(array(S.shape) == array(dims)):
            if tol_mlsvd == -1:
                print('    No compression and no truncation requested by user')
                print('    Working with dimensions', tuple(map(int, dims))) 
            else:
                print('    No compression detected')
                print('    Working with dimensions', tuple(map(int, dims)))                         
        else:
            print('    Compression detected')
            print('    Compressing from', tuple(map(int, dims)), 'to', S.shape)
        if display > 2 or display < -1:
            print('    Compression relative error = {:7e}'.format(best_error))
        print()

    # Increase dimensions if r > min(S.shape).
    S_for_error = S
    S_orig_dims = S.shape
    if R > min(S_orig_dims):
        inflate_status = True
        S = inflate(S, R, S_orig_dims)
    else:
        inflate_status = False

    # For higher order tensors the trunc_dims options is only valid for the original tensor and its MLSVD.
    options.trunc_dims = 0

    # TENSOR TRAIN AND DAMPED GAUSS-NEWTON STAGE

    factors, outputs = highcpd(S, R, options)
    factors = deflate(factors, S_orig_dims, inflate_status)

    # The projected residual gives the full error without reading the original sparse tensor.
    if type(T) == list and out_of_core:
        if profile:
            start = time.time()
        rel_error_core = np.sqrt(max(0.0, Tsize**2 - np.linalg.norm(S_for_error)**2 + dense_cpd_error(S_for_error, factors)**2))/Tsize
        if profile:
            end = time.time()
            print(f"    [profile] CPD projected residual: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")

    # Use the orthogonal transformations to work in the original space.
    if profile:
        start = time.time()
    if U is not None:
        for l in range(L):
            factors[l] = dot(U[l], factors[l])
    if profile:
        end = time.time()
        print(f"    [profile] CPD factor decompression: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")
    
    # FINAL WORKS

    # Compute error.
    if profile:
        start = time.time()
    if U is None or type(T1) == ndarray:
        if U is None:
            rel_error = dense_cpd_error(T, factors)/Tsize
        else:
            T1_approx = empty(T1.shape)
            T1_approx = cpd2unfold1(T1_approx, factors)
            rel_error = fastnorm(T1, T1_approx)/Tsize

        # Go back to the original dimension ordering.
        factors = unsort_dims(factors, ordering)
    else:
        # Go back to the original dimension ordering (sparse case).
        factors = unsort_dims(factors, ordering)
        rel_error = rel_error_core if out_of_core else sparse_cpd_error(data_orig, idxs_orig, dims_orig, Tsize, factors)
    if profile:
        end = time.time()
        print(f"    [profile] CPD final error: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")

    num_steps = 0
    for output in outputs:
        num_steps += output.num_steps
    accuracy = max(0, 100*(1 - rel_error))
    
    if options.display != 0:
        print()
        print('===============================================================================================')
        print('===============================================================================================')
        print('Final results')
        print('    Number of steps =', num_steps)
        print('    Relative error =', rel_error)
        acc = float( '%.6e' % Decimal(accuracy) )
        print('    Accuracy = ', acc, '%')

    final_outputs = make_final_outputs(num_steps, rel_error, accuracy, outputs, options)
    
    return factors, final_outputs


def highcpd(T, R, options):
    """
    This function makes the calls in order to compute the tensor train of T and obtain the final CPD from it. It is 
    important to realize that this function is limited to tensor where each one of its factors is a full rank matrix. 
    In particular, the rank R must be smaller than all dimensions of T.
    """     

    # Create relevant values.
    dims = T.shape
    L = len(dims)
    display = options.display
    max_trials = options.trials
    options.refine = False
    epochs = options.epochs
    profile = options.profile

    # Compute cores of the tensor train of T.
    if profile:
        start = time.time()
    G = cpdtt(T, R)
    if profile:
        end = time.time()
        print(f"    [profile] Tensor train SVD: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")
    if display > 2 or display < -1:
        print('===============================================================================================')
        print('SVD Tensor train error = ', tt_error(T, G, dims, L))
        print('===============================================================================================')
        print()     
    
    if display != 0:
        print('Total of', L-2, 'third order CPDs to be computed:')
        print('===============================================================================================')
   
    cpd_list, outputs, best_Z = cpd_cores(G, max_trials, epochs, R, display, options)
                
    # Compute of factors of T.

    # First factor
    if profile:
        start = time.time()
    factors = [dot(G[0], cpd_list[0][0])]
    # Factors 2 to L-2.
    for l in range(0, L-2):
        factors.append(cpd_list[l][1].copy())
    B = dot(G[-1].T, best_Z)
    factors.append(B)
    factors = equalize(factors, R)
    if profile:
        end = time.time()
        print(f"    [profile] Tensor train factor assembly: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")

    if display > 2 or display < -1:
        G_approx = [G[0]]
        for l in range(1, L-1):
            temp_factors = cpd_list[l-1]
            temp_dims = temp_factors[0].shape[0], temp_factors[1].shape[0], temp_factors[2].shape[0], 
            T_approx = cpd2tens(temp_factors)
            G_approx.append(T_approx)            
        G_approx.append(G[-1])
        print()
        print('===============================================================================================')
        print('CPD Tensor train error = ', tt_error(T, G_approx, dims, L))
        print('===============================================================================================')
    
    return factors, outputs


def tricpd(T, R, options):
    """
    Given a tensor T and a rank R, this function computes an approximated CPD of T with rank R. This function is called
    when the user sets method = 'dGN' or 'als'. The name 'tricpd' is just a remnant of older versions of Tensor Fox 
    which were limited to third order tensors. This function is able to handle high order tensors. 

    Parameters
    ----------
    T : float array
    
    R : int

    options : class

    Returns
    -------
    factors : list of float 2D arrays

    output : class
        This class contains all information needed about the computations made. We summarize these information below.

        - **num_steps**: the total number of steps (iterations) the dGN function used at the two runs.

        - **accuracy**: the accuracy of the solution, which is defined by the formula 100*(1 - rel_error). 0 means 0% of
          accuracy (worst case) and 100 means 100% of accuracy (best case).

        - **rel_error**: relative error ‖T - T_approx‖/‖T‖ of the approximation computed.

        - **step_sizes**: array with the distances between consecutive computed points at each iteration.

        - **errors**: array with the absolute errors of the approximating tensor at each iteration.

        - **improv**: array with the differences between consecutive absolute errors.

        - **gradients**: array with the gradient of the error function at each iteration. We expect that these gradients
          converges to zero as we keep iterating since the objective point is a local minimum.

        - **stop**: it is a list of two integers. The first integer indicates why the dGN stopped at the first run, and
          the second integer indicates why the dGN stopped at the second run (refinement stage). Check the
          functions mlsvd and dGN for more information.
    """ 

    # INITIALIZE RELEVANT VARIABLES 

    # Verify if T is sparse, in which case it will be given as a list with the data.
    if type(T) == list:
        T_orig = T
        dims_orig = array(T_orig[2])
    else:
        dims_orig = T.shape
    L = len(dims_orig)
    
    # Set options.
    initialization = options.initialization
    refine = options.refine
    symm = options.symm
    display = options.display
    tol_mlsvd = options.tol_mlsvd
    method = options.method
    profile = options.profile
    if type(tol_mlsvd) == list:
        tol_mlsvd = tol_mlsvd[0 if L > 3 else 1]
        
    # Verify if T is sparse, in which case it will be given as a list with the data.
    if profile:
        start = time.time()
    if type(T) == list:
        T_orig = T
        data_orig, idxs_orig, dims_orig = T_orig
        out_of_core = isinstance(data_orig, np.memmap) or isinstance(idxs_orig, np.memmap)
        if not out_of_core:
            data_orig = array(data_orig, dtype=float64)
            idxs_orig = array(idxs_orig, dtype=uint64)
        dims_orig = array(dims_orig)
        if display != 0:
            sparse_tensor_info(T_orig)
    
    # Change ordering of indexes to speed-up MLSVD.
    T, ordering = sort_dims(T)     

    if type(T) == list:
        Tsize = sparse_norm_out_of_core(data_orig, idxs_orig, dims_orig) if out_of_core else norm(T[0])
        dims = T[2]
        # Compression is mandatory for sparse tensors. If the user requests tol_mlsvd = -1, the tolerance is set to the 
        # default value of 1e-16.
        if tol_mlsvd == -1:
            print('Executing sparse MLSVD with tol_mlsvd = 1e-16.')
            if type(options.tol_mlsvd) == list:
                options.tol_mlsvd = options.tol_mlsvd.copy()
                options.tol_mlsvd[0 if L > 3 else 1] = 1e-16
            else:
                options.tol_mlsvd = 1e-16
            tol_mlsvd = 1e-16
    else:
        Tsize = norm(T)
        dims = T.shape  
    if profile:
        end = time.time()
        print(f"    [profile] CPD tensor preparation: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")
    
    # COMPRESSION STAGE
    
    if display > 0:
        print('-----------------------------------------------------------------------------------------------')
        print('Computing MLSVD')
    
    # Compute compressed version of T with the MLSVD. We have that T = (U_1, ..., U_L)*S.
    if display > 2 or display < -1:
        S, U, T1, sigmas, best_error = mlsvd(T, Tsize, R, options, ordering=ordering)
    else:
        S, U, T1, sigmas, _ = mlsvd(T, Tsize, R, options, ordering=ordering)
    dims_cmpr = S.shape

    # When the tensor is symmetric we want S to have equal dimensions. 
    if symm and U is not None:
        R_min = min(dims_cmpr)
        dims_cmpr = [R_min for l in range(L)]
        dims_cmpr_slices = tuple(slice(R_min) for l in range(L))
        S = S[dims_cmpr_slices]
        U = [U[l][:, :R_min] for l in range(L)]
          
    if display > 0:
        if multiply_dims(array(dims_cmpr) == array(dims)):
            if tol_mlsvd == -1:
                print('    No compression and no truncation requested by user')
                print('    Working with dimensions', tuple(map(int, dims))) 
            else:
                print('    No compression detected')
                print('    Working with dimensions', tuple(map(int, dims)))                         
        else:
            print('    Compression detected')
            print('    Compressing from', tuple(map(int, dims)), 'to', S.shape)
        if display > 2:
            print('    Compression relative error = {:7e}'.format(best_error))
            
    # GENERATION OF STARTING POINT STAGE
        
    # Generate initial to start d
    if display > 2 or display < -1:
        init_factors, init_error = starting_point(T, Tsize, S, U, R, ordering, options, out_of_core=type(T) == list and out_of_core)
    else:  
        init_factors = starting_point(T, Tsize, S, U, R, ordering, options, out_of_core=type(T) == list and out_of_core)
    
    if display > 0:
        print('-----------------------------------------------------------------------------------------------')        
        if type(initialization) == list:
            print('Type of initialization: user')
        else:
            print('Type of initialization:', initialization)
        if display > 2:
            print('    Initial guess relative error = {:5e}'.format(init_error))
    
    # DAMPED GAUSS-NEWTON STAGE 
    
    if display > 0:
        print('-----------------------------------------------------------------------------------------------')
        print(f'Computing rank-{R} CPD')
    
    # Compute the approximated tensor in coordinates with dGN or ALS.
    if method == 'als':
        factors, step_sizes_main, errors_main, improv_main, gradients_main, stop_main = \
            als(S, deepcopy(init_factors), R, options)
    else:
        factors, step_sizes_main, errors_main, improv_main, gradients_main, stop_main = \
            dGN(S, deepcopy(init_factors), R, options)

    if type(T) == list and out_of_core:
        if profile:
            start = time.time()
        rel_error_core = np.sqrt(max(0.0, Tsize**2 - np.linalg.norm(S)**2 + dense_cpd_error(S, factors)**2))/Tsize
        if profile:
            end = time.time()
            print(f"    [profile] CPD projected residual: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")

    # Use the orthogonal transformations to work in the original space.
    if profile:
        start = time.time()
    if U is not None:
        for l in range(L):
            factors[l] = dot(U[l], factors[l])
    if profile:
        end = time.time()
        print(f"    [profile] CPD factor decompression: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")
    
    # REFINEMENT STAGE

    # If T is sparse, no refinement is made.
    if type(T) == list:
        options.refine = False
        refine = False
    
    if refine:   
        if display > 0:
            print()
            print('===============================================================================================') 
            print('Computing refinement of solution') 
     
        if display > 2:
            if U is None:
                init_error = dense_cpd_error(T, factors)/Tsize
            else:
                T1_approx = empty(T1.shape)
                T1_approx = cpd2unfold1(T1_approx, factors)
                init_error = fastnorm(T1, T1_approx)/Tsize
            print('    Initial guess relative error = {:5e}'.format(init_error))

        if display > 0:
            print('-----------------------------------------------------------------------------------------------')
            print(f'Computing rank-{R} CPD')

        if method == 'als':
            factors, step_sizes_refine, errors_refine, improv_refine, gradients_refine, stop_refine = \
                als(T, deepcopy(factors), R, options)
        else:
            factors, step_sizes_refine, errors_refine, improv_refine, gradients_refine, stop_refine = \
                dGN(T, deepcopy(factors), R, options)

    else:
        step_sizes_refine = array([0])
        errors_refine = array([0])
        improv_refine = array([0]) 
        gradients_refine = array([0]) 
        stop_refine = 8
    
    # FINAL WORKS

    # Compute error.
    if profile:
        start = time.time()
    if U is None or type(T1) == ndarray:
        rel_error = dense_cpd_error(T, factors)/Tsize if U is None or refine else None
        T1_approx = None if rel_error is not None else cpd2unfold1(empty(T1.shape), factors)

        # Go back to the original dimension ordering.
        factors = unsort_dims(factors, ordering)
        init_factors = unsort_dims(init_factors, ordering)

        # Save and display final informations.
        output = output_info(T1, Tsize, T1_approx,
                                 step_sizes_main, step_sizes_refine,
                                 errors_main, errors_refine,
                                 improv_main, improv_refine,
                                 gradients_main, gradients_refine,
                                 stop_main, stop_refine, init_factors,
                                 options, relative_error=rel_error)
    else:
        # Go back to the original dimension ordering (sparse case).
        factors = unsort_dims(factors, ordering)

        # Save and display final informations.
        output = output_info(T_orig, Tsize, factors,
                                 step_sizes_main, step_sizes_refine,
                                 errors_main, errors_refine,
                                 improv_main, improv_refine,
                                 gradients_main, gradients_refine,
                                 stop_main, stop_refine, init_factors,
                                 options, relative_error=rel_error_core if out_of_core else None)
    if profile:
        end = time.time()
        print(f"    [profile] CPD final error and output: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")

    if display > 0:
        print('===============================================================================================')
        print('Final results')
        if refine:
            print('    Number of steps =', output.num_steps)
        else:
            print('    Number of steps =', output.num_steps)
        print('    Relative error =', output.rel_error)
        acc = float( '%.6e' % Decimal(output.accuracy) )
        print('    Accuracy = ', acc, '%')
    
    return factors, output


def bicpd(T, R, fixed_factor, options):
    """
    Practically the same as tricpd, but this function keeps the some factor fixed during all the computations. This
    function is to be used as part of the tensor train cpd.
    """

    # INITIALIZE RELEVANT VARIABLES 

    # Extract all variable from the class of options.
    initialization = options.initialization
    refine = options.refine
    symm = options.symm
    display = options.display
    tol_mlsvd = options.tol_mlsvd
    bi_method = options.bi_method_parameters[0]
    profile = options.profile
    if type(tol_mlsvd) == list:
        tol_mlsvd = tol_mlsvd[1]

    # Set the other variables.
    m, n, p = T.shape
    Tsize = norm(T)
    ordering = [0, 1, 2]
                           
    # Test consistency of dimensions and rank.
    if profile:
        start = time.time()
    consistency(R, (m, n, p), options)
    if profile:
        end = time.time()
        print(f"    [profile] CPD consistency check: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")
    
    # COMPRESSION STAGE
    
    if display > 0:
        print('-----------------------------------------------------------------------------------------------') 
        print('Computing MLSVD of T')

    # Compute compressed version of T with the MLSVD. We have that T = (U1, U2, U3)*S.
    if display > 2 or display < -1:
        S, U, T1, sigmas, best_error = mlsvd(T, Tsize, R, options)
    else:
        S, U, T1, sigmas, _ = mlsvd(T, Tsize, R, options)
    R1, R2, R3 = S.shape
    if U is not None:
        U1, U2, U3 = U

    # When the tensor is symmetric we want S to have equal dimensions. 
    if symm and U is not None:
        R_min = min(R1, R2, R3)
        R1, R2, R3 = R_min, R_min, R_min
        S = S[:R_min, :R_min, :R_min]
        U1, U2, U3 = U1[:, :R_min], U2[:, :R_min], U3[:, :R_min]
          
    if display > 0:
        if (R1, R2, R3) == (m, n, p):
            if tol_mlsvd == -1:
                print('    No compression and no truncation requested by user')
                print('    Working with dimensions', T.shape) 
            else:
                print('    No compression detected')
                print('    Working with dimensions', T.shape)                           
        else:
            print('    Compression detected')
            print('    Compressing from', T.shape, 'to', S.shape)
        if display > 2:
            print('    Compression relative error = {:7e}'.format(best_error))

    # GENERATION OF STARTING POINT STAGE
        
    # Generate initial to start d
    if display > 2 or display < -1:
        [X, Y, Z], init_error = starting_point(T, Tsize, S, U, R, ordering, options)
    else:  
        [X, Y, Z] = starting_point(T, Tsize, S, U, R, ordering, options)
    init_factors = deepcopy([X, Y, Z])

    # Discard the factor computed in start_point and use the previous one. Then project it on the compressed space.
    if fixed_factor[1] == 0:
        X = fixed_factor[0].copy() if U is None else dot(U1.T, fixed_factor[0])
        X = [X, 0]
    elif fixed_factor[1] == 1:
        Y = fixed_factor[0].copy() if U is None else dot(U2.T, fixed_factor[0])
        Y = [Y, 1]
    elif fixed_factor[1] == 2:
        Z = fixed_factor[0].copy() if U is None else dot(U3.T, fixed_factor[0])
        Z = [Z, 2]
    
    if display > 0:
        print('-----------------------------------------------------------------------------------------------')        
        if type(initialization) == list:
            print('Type of initialization: fixed + user')
        else:
            print('Type of initialization: fixed +', initialization)
        if display > 2:
            if fixed_factor[1] == 0:
                temp_factors = [X[0], Y, Z]
            elif fixed_factor[1] == 1:
                temp_factors = [X, Y[0], Z]
            elif fixed_factor[1] == 2:
                temp_factors = [X, Y, Z[0]]
            if U is None:
                init_error = dense_cpd_error(T, temp_factors)/Tsize
            else:
                temp_factors = [dot(U1, temp_factors[0]), dot(U2, temp_factors[1]), dot(U3, temp_factors[2])]
                init_error = dense_cpd_error(T, temp_factors)/Tsize           
            print('    Initial guess relative error = {:5e}'.format(init_error))
    
    # DAMPED GAUSS-NEWTON STAGE 
    
    if display > 0:
        print('-----------------------------------------------------------------------------------------------') 
        print(f'Computing rank-{R} CPD of T')
    
    # Compute the approximated tensor in coordinates with dGN or ALS. 
    if bi_method == 'als':
        factors, step_sizes_main, errors_main, improv_main, gradients_main, stop_main = \
            als(S, deepcopy([X, Y, Z]), R, options, is_bicpd=True)
    else:
        factors, step_sizes_main, errors_main, improv_main, gradients_main, stop_main = \
            dGN(S, deepcopy([X, Y, Z]), R, options)
    X, Y, Z = factors
 
    # FINAL WORKS
    
    # Use the orthogonal transformations to obtain the CPD of T.
    if profile:
        start = time.time()
    if U is not None:
        if fixed_factor[1] == 0:               
            Y = dot(U2, Y)
            Z = dot(U3, Z)
        elif fixed_factor[1] == 1:               
            X = dot(U1, X)
            Z = dot(U3, Z)
        elif fixed_factor[1] == 2:               
            X = dot(U1, X)
            Y = dot(U2, Y)
    if profile:
        end = time.time()
        print(f"    [profile] CPD factor decompression: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")

    # Compute error.
    if profile:
        start = time.time()
    if fixed_factor[1] == 0:
        temp_factors = [fixed_factor[0], Y, Z]
    elif fixed_factor[1] == 1:
        temp_factors = [X, fixed_factor[0], Z]
    elif fixed_factor[1] == 2:
        temp_factors = [X, Y, fixed_factor[0]]
    rel_error = dense_cpd_error(T, temp_factors)/Tsize if U is None and not refine else None
    T1_approx = None if U is None else cpd2unfold1(empty(T1.shape), temp_factors)
    
    # Save and display final information.
    step_sizes_refine = array([0])
    errors_refine = array([0])
    improv_refine = array([0]) 
    gradients_refine = array([0]) 
    stop_refine = 5 
    output = output_info(T1, Tsize, T1_approx,
                             step_sizes_main, step_sizes_refine,
                             errors_main, errors_refine,
                             improv_main, improv_refine,
                             gradients_main, gradients_refine,
                             stop_main, stop_refine, init_factors,
                             options, relative_error=rel_error)
    if profile:
        end = time.time()
        print(f"    [profile] CPD final error and output: {round(end - start, 7)} seconds | RAM: {memory_usage():.3f} GiB")

    if display > 0:
        print('===============================================================================================')
        print('Final results of bicpd')
        if refine:
            print('    Number of steps =', output.num_steps)
        else:
            print('    Number of steps =', output.num_steps)
        print('    Relative error =', output.rel_error)
        acc = float( '%.6e' % Decimal(output.accuracy) )
        print('    Accuracy = ', acc, '%')
    
    return X, Y, Z, output
           

def find_rank(T, options=None, plot=True, trials=3, step=1, tol=1e-14, Rmax=None):
    """
    This function computes several approximations of T for r = 1...max rank. These computations will be used to
    determine the (most probable) rank of T. The function also returns an array `errors_per_rank` with the relative
    errors for each rank computed. It is relevant to say that the rank r computed can also be the `border rank` of T,
    not the actual rank. The idea is that the minimum of ‖T - T_approx‖, for each rank r, stabilizes when T_approx has
    the same rank as T. This function also plots the graph of the errors so the user are able to visualize the moment
    when the error stabilizes.
    
    Parameters
    ----------
    T : float array or list

    options : class or bool
        The user can give the options to the cpd function if necessary.

    plot : bool
        If True (default), the program creates a plot with the relation between the error and rank.

    trial : int
        Number of times the program will compute a CPD for the same rank. The idea is to retain only the best one.

    step : int
        Size of the step/jump between two consecutive ranks to test.

    tol : float
        Main tolerance for the relative error.

    Rmax : int
        Maximum value to test. If None (default), If it is None, the theoretical maximum will be calculated.
            
    Returns
    -------
    final_rank : int
        The best computed rank of T.

    errors_per_rank : float 1D array
        The error ‖T - T_approx‖/‖T‖ computed for each rank.
    """
    
    # Verify if T is sparse, in which case it will be given as a list with the data.
    if type(T) == list:
        data, idxs, dims = T
        dims = array(dims)
    else:
        dims = T.shape
    L = len(dims)
    warmup(L)
    
    # Set options
    options = make_options(options)

    # START THE PROCESS OF FINDING THE RANK
    
    if Rmax is None:
        if L > 3:
            if options.method == 'dGN':
                sorted_dims = sort(array(dims))
                Rmax = multiply_dims(sorted_dims[1:])
            else:
                Rmax = np.min(dims)
        else:
            m, n, p = dims
            Rmax = min(m*n, m*p, n*p) 
    Rmin = 1
    rel_error = np.nan
        
    # error_per_rank saves the relative error of the CPD for each rank r.
    error_per_rank = np.full(Rmax, np.nan, dtype=np.float64)
    
    print('Start searching for rank')
    print('Stops at R =', Rmax, ' or less')
    print('-----------------------------')

    for r in range(Rmin, Rmax+1, step):  
        s = f"Testing R = {r} (previous error = {rel_error})"
        sys.stdout.write('\r'+s)
    
        best_error = inf
        for t in range(trials):
            factors, output = cpd(T, r, options)
            rel_error = output.rel_error
            if rel_error < best_error:
                best_error = rel_error
    
        # Save relative error of this approximation.
        error_per_rank[r-1] = best_error
        
        # STOPPING CONDITIONS
        
        # Error small enough.
        if best_error < tol:
            final_rank = r
            final_error = best_error
            break

        # Difference between errors small enough.
        if r >= Rmin + step:
            if np.abs(error_per_rank[r-1] - error_per_rank[r-step-1]) < min(1e-5, tol * 1e6):
                if best_error < 0.5:
                    final_rank = nanargmin(error_per_rank[0:r])+1
                    final_error = error_per_rank[final_rank-1]
                    break

        # Error decreased orders of magnitude abruptly.
        if r >= Rmin + 2*step:
            previous_diff = np.abs(error_per_rank[r-step-1] - error_per_rank[r-2*step-1])
            current_diff = np.abs(error_per_rank[r-1] - error_per_rank[r-step-1])
            if previous_diff > 100*current_diff:
                if best_error < 0.5:
                    final_rank = r-step
                    final_error = error_per_rank[final_rank-1]
                    break
    
    # SAVE LAST INFORMATION
    
    error_per_rank = error_per_rank[0:r]
    mask = ~np.isnan(error_per_rank)
    x_to_plot = np.arange(1, r+1)[mask]
    arr_to_plot = error_per_rank[mask]
            
    # DISPLAY AND PLOT ALL RESULTS
    try:
        print('\nEstimated rank(T) =', final_rank)
        print('Relative error =', final_error)
    except:
        final_rank = nanargmin(error_per_rank[0:r])+1
        final_error = error_per_rank[final_rank-1]
        print('\nEstimated rank(T) =', final_rank)
        print('Relative error =', final_error)
    
    if plot:
        plt.figure(figsize=[12, 4])
        plt.plot(x_to_plot, arr_to_plot, '-s', color='blue')
        plt.plot(final_rank, final_error, marker='s', color='red')
        plt.xlabel('Rank')
        plt.ylabel('Relative error')
        if final_error > 0:
            plt.yscale('log')
        if r > 20:
            plt.xticks(range(1, r+1, int((r+1)/20)))
        else:
            plt.xticks(range(1, r+1))
        plt.grid()
        plt.show()
            
    return int(final_rank), error_per_rank


def find_mlsvd(T, options=None, plot=True, trials=3, step=1, tol=1e-14, Rmax=None):
    """
    This function computes several approximations for the MLSVD of T for svd_n_components = 1...max rank. These
    computations will be used to determine the (most probable) multilinear rank of T. The function also returns the
    decomposition associated with the selected svd_n_components.

    Parameters
    ----------
    T : float array or list

    options : class or bool
        The user can give the options to the cpd function if necessary.

    plot : bool
        If True (default), the program creates a plot with the relation between the error and rank.

    trials : int
        Number of times the program will compute an MLSVD for the same rank. The idea is to retain only the best one.

    step : int
        Size of the step/jump between two consecutive ranks to test.

    tol : float
        Main tolerance for the relative error.

    Rmax : int
        Maximum value to test. If None (default), If it is None, the theoretical maximum will be calculated.

    The return values are int(final_svd_n_components), error_per_svd_n_components, S, U, sigmas, ordering.

    Returns
    -------
    final_svd_n_components : int
        The selected svd_n_components associated to T.

    error_per_svd_n_components : float 1-D array
        The error ‖T - (U_1, ..., U_L)*S‖/‖T‖ computed for each svd_n_components.

    S : array
        The best core tensor computed for the selected svd_n_components.

    U : arrays
        The unitary arrays of the decomposition associated to S.

    sigmas : list of float 1-D arrays
        List with arrays of the sigmas associated to S.

    ordering : list of ints
        Since the MLSVD may change the index ordering, this list is necessary to retrieve the original ordering.
    """

    # Verify if T is sparse, in which case it will be given as a list with the data.
    if type(T) == list:
        data, idxs, dims = T
        dims = array(dims)
    else:
        dims = T.shape
    L = len(dims)

    # Compute the Frobenius norm of T.
    if type(T) == list:
        if isinstance(data, np.memmap):
            Tsize = sparse_norm_out_of_core(data, idxs, dims)
        else:
            Tsize = norm(data)
    else:
        Tsize = norm(T)

    # Change ordering of indexes to speed-up MLSVD.
    T_sorted, ordering = sort_dims(T)

    # Set options.
    options = make_options(options)
    options.display = 5

    # START THE PROCESS OF FINDING THE MLSVD.

    if Rmax is None:
        if L > 3:
            sorted_dims = sort(array(dims))
            Rmax = multiply_dims(sorted_dims[1:])
        else:
            m, n, p = dims
            Rmax = min(m*n, m*p, n*p)

    Rmin = 1
    rel_error = np.nan
    S = np.zeros([])
    best_mlsvd = None
    previous_mlsvd = None
    best_error_so_far = inf
    final_svd_n_components = None

    # error_per_svd_n_components saves the relative error of the MLSVD for each svd_n_components.
    error_per_svd_n_components = []

    print('Start searching for MLSVD')
    print('Stops at svd_n_components =', Rmax, ' or less')
    print('-----------------------------------------')

    for r in range(Rmin, Rmax+1, step):
        svd_n_components = r
        options.svd_n_components = svd_n_components
        s = f"Testing svd_n_components = {svd_n_components} (previous shape = {S.shape}    previous error = {rel_error})"
        sys.stdout.write('\r'+s)

        best_error = inf
        best_S, best_U, best_sigmas = None, None, None

        for t in range(trials):
            S, U, T1, sigmas = None, None, None, None
            S, U, T1, sigmas, rel_error = mlsvd(T_sorted, Tsize, 0, options, ordering=ordering)

            if np.isfinite(rel_error) and rel_error < best_error:
                best_error = rel_error
                best_S = S
                best_U = U
                best_sigmas = sigmas

        # Save the best decomposition found so far.
        if best_error < best_error_so_far:
            best_error_so_far = best_error
            best_mlsvd = (best_S, best_U, best_sigmas)

        # Save relative error of this approximation.
        if not np.isfinite(best_error):
            best_error = np.nan

        error_per_svd_n_components.extend([np.nan]*(r-1-len(error_per_svd_n_components)))
        error_per_svd_n_components.append(best_error)

        # STOPPING CONDITIONS.

        # Error small enough.
        if best_error < tol:
            final_svd_n_components = r
            final_error = best_error
            final_S = best_S
            final_U = best_U
            final_sigmas = best_sigmas
            break

        # Difference between errors small enough.
        if r >= Rmin + step:
            if np.abs(error_per_svd_n_components[r-1] - error_per_svd_n_components[r-step-1]) < min(1e-5, tol * 1e6):
                if best_error < 0.5:
                    final_svd_n_components = nanargmin(error_per_svd_n_components[0:r])+1
                    final_error = error_per_svd_n_components[final_svd_n_components-1]
                    final_S, final_U, final_sigmas = best_mlsvd
                    break

        # Error decreased orders of magnitude abruptly.
        if r >= Rmin + 2*step:
            previous_diff = np.abs(error_per_svd_n_components[r-step-1] - error_per_svd_n_components[r-2*step-1])
            current_diff = np.abs(error_per_svd_n_components[r-1] - error_per_svd_n_components[r-step-1])
            if previous_diff > 100*current_diff:
                if best_error < 0.5:
                    final_svd_n_components = r-step
                    final_error = error_per_svd_n_components[final_svd_n_components-1]
                    final_S, final_U, final_sigmas = previous_mlsvd
                    break

        # Save the best decomposition associated with the current svd_n_components.
        previous_mlsvd = (best_S, best_U, best_sigmas)

    # SAVE LAST INFORMATION.

    if best_mlsvd is None:
        raise ValueError('No valid MLSVD was found.')

    if final_svd_n_components is None:
        final_svd_n_components = nanargmin(error_per_svd_n_components)+1
        final_error = error_per_svd_n_components[final_svd_n_components-1]
        final_S, final_U, final_sigmas = best_mlsvd

    # Release decompositions that are no longer needed.
    del S, U, T1, sigmas
    del best_S, best_U, best_sigmas
    del best_mlsvd, previous_mlsvd

    error_per_svd_n_components = np.array(error_per_svd_n_components)
    mask = ~np.isnan(error_per_svd_n_components)
    x_to_plot = np.arange(1, r+1)[mask]
    arr_to_plot = error_per_svd_n_components[mask]

    # DISPLAY AND PLOT ALL RESULTS.

    print('\nsvd_n_components(T) =', final_svd_n_components)
    print('Relative error =', final_error)

    if plot:
        plt.figure(figsize=[12, 4])
        plt.plot(x_to_plot, arr_to_plot, '-s', color='blue')
        plt.plot(final_svd_n_components, final_error, marker='s', color='red')
        plt.xlabel('svd_n_components')
        plt.ylabel('Relative error')
        if final_error > 0:
            plt.yscale('log')
        if r > 20:
            plt.xticks(range(1, r+1, int((r+1)/20)))
        else:
            plt.xticks(range(1, r+1))
        plt.grid()
        plt.show()

    return int(final_svd_n_components), error_per_svd_n_components, final_S, final_U, final_sigmas, ordering


def stats(T, R, options=None, num_samples=100):
    """
    This function makes several calls of the Gauss-Newton function with random initial points. Each call turns into a 
    sample to recorded so we can make statistics estimate. By default this functions takes 100 samples to analyze. The
    user may choose the number of samples the program makes, but the computational time may be very costly. Also, the
    user may choose the maximum number of iterations and the tolerance to be used in each Gauss-Newton function. The
    outputs plots with general information about all the trials. These information are the following:

    - The total time spent in each trial.

    - The number of steps used in each trial.

    - The relative error ‖T - T_approx‖/‖T‖ obtained in each trial.


    Parameters
    ----------
    T : float array or list

    R : int
        The desired rank of the approximating tensor.

    options : class or bool
        The user can give the options to the cpd function if necessary.

    num_samples : int
        Total of CPDs we want to compute to make statistics. Default is 100.
        
    Returns
    -------
    times, steps, errors : arrays
        Each times[i], steps[i], errors[i] correspond to the time spent, number of steps and error of the i-th trial.
    """
    
    # Verify if T is sparse, in which case it will be given as a list with the data.
    if type(T) == list:
        data, idxs, dims = T
        dims = array(dims)
    else:
        dims = T.shape
    L = len(dims)
    options = make_options(options)

    # Compute the norm of T.
    Tsize = norm(T[0]) if type(T) == list else norm(T)

    # Change ordering of indexes to speed-up MLSVD.
    T_sorted, ordering = sort_dims(T)

    # Comnpute MLSVD.
    if type(T) == list:
        S, U, T1, sigmas, error = mlsvd(T_sorted, Tsize, R, options, ordering=ordering)
    else:
        S, U, T1, sigmas, error = mlsvd(T_sorted, Tsize, R, options)

    # INITIALIZE RELEVANT ARRAYS
    
    times = empty(num_samples)
    steps = empty(num_samples)
    errors = empty(num_samples)
    stops = empty(num_samples)
      
    # BEGINNING OF SAMPLING AND COMPUTING
    
    # At each run, the program computes a CPD for T with random guess for initial point.
    for trial in range(1, num_samples+1):            
        start = time.time()

        options.tol_mlsvd = -1    # this options makes the program to skip the compression step, which is unnecessary now

        # Compute CPD for the core tensor.
        factors, output = cpd(S, R, options)      

        # Go back to the original dimension ordering.
        factors_ordered = unsort_dims(factors, ordering)
        U_ordered = unsort_dims(U, ordering)
        factors = [np.dot(u, w) for u, w in zip(U_ordered, factors_ordered)]

        # Compute CPD error in the original space.
        if type(T) == list:
            rel_error = sparse_residual_out_of_core(T[0], T[1], T[2], Tsize, factors)
        else:
            T_approx = cpd2tens(factors)
            rel_error = norm(T - T_approx)/norm(T)

        end = time.time()

        # Update info.
        num_steps = output.num_steps  
        times[trial-1] = end - start
        steps[trial-1] = num_steps
        errors[trial-1] = rel_error
        stops[trial-1] = output.stop[0]
        
        # Display progress bar.
        x = 100*trial//num_samples
        s = "[" + x*"=" + (100-x)*" " + "]" + " " + str( np.round(100*trial/num_samples, 2) ) + "%"
        sys.stdout.write('\r'+s)
     
    # PLOT HISTOGRAMS AND PIE CHART

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax = axes.flat

    ax[0].hist(times, 50, edgecolor='black')
    ax[0].set_xlabel('Seconds')
    ax[0].set_ylabel('Quantity')
    ax[0].set_title('Histogram of the total time')

    ax[1].hist(steps, 50, edgecolor='black')
    ax[1].set_xlabel('Number of steps')
    ax[1].set_ylabel('Quantity')
    ax[1].set_title('Histogram of the number of steps')

    errors_plt = deepcopy(errors)
    errors_plt[errors_plt == 0] = np.min(errors_plt[errors_plt != 0])
    bins = np.geomspace(np.min(errors_plt), np.max(errors_plt), 51)
    ax[2].hist(errors_plt, bins=bins, edgecolor='black')
    ax[2].set_xlabel(r'$ \|T - \tilde{T}\|/\|T\|$')
    ax[2].set_ylabel('Quantity')
    ax[2].set_xscale('log')
    ax[2].set_title('Histogram of the relative errors')

    # PLOT PIE CHART

    stops_dict = {'0': 0, '1': 0, '2': 0, '3': 0, '4': 0, '5': 0, '6': 0, '7': 0}
    for x in stops:
        stops_dict[str(int(x))] += 1

    orig_labels = [
        'Relative error is small',
        'Steps is small',
        'Improvement is small',
        'Gradient is small',
        'Average error increased',
        'Limit of iterations reached',
        'dGN diverged',
        'Average improvement is small'
    ]

    labels = []
    sizes = []
    for i in range(8):
        if stops_dict[str(i)] > 0:
            labels.append(orig_labels[i])
            sizes.append(100*stops_dict[str(i)]/num_samples)

    ax[3].pie(sizes, autopct='%1.1f%%', shadow=False, startangle=90)
    ax[3].axis('equal')
    ax[3].set_title('Distribution of stopping conditions')
    ax[3].legend(labels, loc='best')

    plt.tight_layout()
    plt.show()

    return times, steps, errors, stops


def foxit(T, R, options=None, bestof=1):
    """
    This is a special function made for the convenience of the user, i.e., this function makes the following:

    1. computes the desired CPD with the requested options

    2. prints the relevant results on the screen

    3. prints the parameters used

    4. plots the evolution of the step sizes, errors, improvements and gradients


    Additionally, the extra option 'bestof' tells the program to compute a certain number of CPDs and retain only the
    best one.
    """

    best_error = inf
    if type(T) == list:
        data, idxs, dims = T
        dims = array(dims)
    else:
        dims = T.shape
    L = len(dims)
    options = make_options(options)
    
    # Compute the norm of T.
    Tsize = norm(T[0]) if type(T) == list else norm(T)

    # Change ordering of indexes to speed-up MLSVD.
    T_sorted, ordering = sort_dims(T)

    # Comnpute MLSVD.
    if type(T) == list:
        S, U, T1, sigmas, error = mlsvd(T_sorted, Tsize, R, options, ordering=ordering)
    else:
        S, U, T1, sigmas, error = mlsvd(T_sorted, Tsize, R, options)

    for i in range(bestof):
        options.tol_mlsvd = -1    # this options makes the program to skip the compression step, which is unnecessary now
        
        # Compute CPD for the core tensor.
        factors, output = cpd(S, R, options)
        
        # Go back to the original dimension ordering.
        factors_ordered = unsort_dims(factors, ordering)
        U_ordered = unsort_dims(U, ordering)
        factors = [np.dot(u, w) for u, w in zip(U_ordered, factors_ordered)]

        # Compute CPD error in the original space.
        if type(T) == list:
            rel_error = sparse_residual_out_of_core(T[0], T[1], T[2], Tsize, factors)
        else:
            T_approx = cpd2tens(factors)
            rel_error = norm(T - T_approx)/norm(T)
        
        if rel_error < best_error:
            best_error = rel_error
            best_factors = deepcopy(factors)
            best_output = deepcopy(output)

    print('Final results')
    print('    Number of steps =', best_output.num_steps)
    print('    Relative error =', best_error)
    acc = float( '%.6e' % Decimal(100 * (1 - best_error)))
    print('    Accuracy = ', acc, '%')
    print()
    print('==========================================================================')
    print()
    print('Parameters used')
    print('    initialization:', options.initialization)
    print('    maximum of iterations:', options.maxiter)
    print('    error tolerance:', options.tol)
    print('    steps size tolerance:', options.tol_step)
    print('    improvement tolerance:', options.tol_improv)
    print('    gradient norm tolerance:', options.tol_grad)
    print('    inner algorithm parameters:') 
    if options.method == 'als':
        print('        method: alternating least squares')
    elif options.method == 'ttcpd':
        print('        method: tensor train cpd')
    elif options.inner_method == 'cg_static':
        print('        method: conjugate gradient static')
        print('        cg maximum of iterations:', options.cg_maxiter)
        print('        cg tolerance:', options.cg_tol)
    elif options.inner_method == 'cg':
        print('        method: conjugate gradient dynamic/random')
        print('        cg factor:', options.cg_factor)
        print('        cg tolerance:', options.cg_tol)
    elif options.inner_method == 'direct':
        print('        method: direct solver')
    elif type(options.inner_method) == list:
        print('        method: hybrid strategy')
    print()

    plt.figure(figsize=[12, 4])
    if options.refine:

        # sz1 is the size of the arrays of the main stage.
        sz1 = best_output.step_sizes[0].size
        x1 = arange(sz1)
        # sz2 is the size of the arrays of the refinement stage.
        sz2 = best_output.step_sizes[1].size
        x2 = arange(sz1-1, sz1 + sz2 - 1)

        # Step sizes
        plt.plot(x1, best_output.step_sizes[0], 'k-', markersize=2, label='Step sizes - Main')
        plt.plot(x2, best_output.step_size[1], 'k--', markersize=2, label='Step sizes - Refinement')

        # Errors
        plt.plot(x1, best_output.errors[0], 'b-', markersize=2, label='Relative errors - Main')
        plt.plot(x2, best_output.errors[1], 'b--', markersize=2, label='Relative errors - Refinement')

        # Improvements
        plt.plot(x1, best_output.improv[0], 'g-', markersize=2, label='Improvements - Main')
        plt.plot(x2, best_output.improv[1], 'g--', markersize=2, label='Improvements - Refinement')

        # Gradients
        plt.plot(x1, best_output.gradients[0], 'r-', markersize=2, label='Gradients - Main')
        plt.plot(x2, best_output.gradients[1], 'r--', markersize=2, label='Gradients - Refinement')

        plt.xlabel('iteration')
        plt.yscale('log')
        plt.grid()
        plt.legend()
        plt.show()

    else:
        # sz1 is the size of the arrays of the main stage.
        sz1 = best_output.step_sizes[0].size
        x1 = arange(sz1)

        # Step sizes
        plt.plot(x1, best_output.step_sizes[0], 'k-', markersize=2, label='Step sizes - Main')

        # Errors
        plt.plot(x1, best_output.errors[0], 'b-', markersize=2, label='Relative errors - Main')

        # Improvements
        plt.plot(x1, best_output.improv[0], 'g-', markersize=2, label='Improvements - Main')

        # Gradients
        plt.plot(x1, best_output.gradients[0], 'r-', markersize=2, label='Gradients - Main')

        plt.xlabel('iteration')
        plt.yscale('log')
        plt.grid()
        plt.legend()
        plt.show()

    return best_factors, best_output


def cpdtt(T, R):
    """
    Function to compute the tensor train cores of T with specific format to obtain the CPD of T. This tensor train
    follows the format dims[0] x R -> R x dims[1] x R -> ... -> R x dims[L-2] x R -> R x dims[L-1].
    """

    # Compute dimensions and norm of T.
    dims = array(T.shape)
    L = len(dims)
    
    # List of cores.
    G = []
    
    # Compute remaining cores, except for the last one.
    r1, r2 = 1, R
    V = T
    for l in range(0, L-1):
        V, g = tt_core(V, dims, r1, r2, l)
        r1, r2 = R, R
        G.append(g)
        
    # Last core.
    G.append(V)
    
    return G


def warmup(L):
    """
    Compile the CPD routines used by Tensor Fox with small inputs. L can be an integer or a list of integers between 3 
    and 12. 
    """

    orders = [L] if isinstance(L, (int, np.integer)) else L
    if not isinstance(orders, list) or not orders or any(
            not isinstance(l, (int, np.integer)) or isinstance(l, (bool, np.bool_))
            or not 3 <= l <= 12 for l in orders):
        raise ValueError('L must be an integer or a nonempty list of integers between 3 and 12.')
    orders = list(dict.fromkeys(map(int, orders)))
    layouts = ('C', 'F', 'A')
    float_types = (np.float64, np.float32)
    index_types = (np.int64, np.uint64, np.int32, np.uint32)

    def small(shape, layout='C', dtype=np.float64, readonly=False):
        # A strided view with the same shape as its contiguous counterparts.
        if layout == 'A':
            a = np.ones(shape[:-1] + (2*shape[-1],), dtype=dtype)[..., ::2]
        else:
            a = np.ones(shape, dtype=dtype, order=layout)
        if readonly:
            a.flags.writeable = False
        return a

    def advance(n=1):
        nonlocal done, percent
        done += n
        new_percent = 100*done//total
        if new_percent > percent:
            print(f'\r    {new_percent:3d}%', end='\n' if new_percent == 100 else '', flush=True)
            percent = new_percent

    rng_state = np.random.get_state()
    threads = numba.get_num_threads()
    np.random.seed(0)
    
    try:
        # Small CPDs: exercise actual call paths and combinations of signatures.
        with tempfile.TemporaryDirectory(prefix='tensorfox_warmup_') as directory:
            for order in orders:
                print('Warm-up: order', order, 'CPDs')
                shape = (2,)*order
                T = np.random.random(shape)
                # Unequal dimensions exercise rectangular Hessian blocks and axis sorting.
                T_rect = np.random.random((2, 3) + (2,)*(order-2))
                T_slice = np.random.random(shape[:-1] + (4,))[..., ::2]
                T_readonly = T.copy()
                T_readonly.flags.writeable = False
                idxs = array(list(np.ndindex(shape)), dtype=np.uint64)
                idxs = idxs[::2].copy()
                # Keep each mode active, including the last one.
                idxs[-1] = 1
                values = T[tuple(idxs.T)].copy()
                sparse = [values, idxs, shape]
                data_path = os.path.join(directory, 'data.npy')
                idxs_path = os.path.join(directory, 'idxs.npy')
                np.save(data_path, values)
                np.save(idxs_path, idxs)
                cases = [
                    ('dense dGN sequential', T, {}),
                    ('dense dGN classic', np.asfortranarray(T), {'mlsvd_method': 'classic'}),
                    ('dense dGN static CG', T_rect, {'inner_method': 'cg_static', 'refine': True, 'svd_n_components': 2}),
                    ('dense dGN direct', T_rect, {'inner_method': 'direct', 'tol_mlsvd': -1}),
                    ('dense dGN mixed', T, {'inner_method': ['als', 'cg']}),
                    ('dense ALS', T, {'method': 'als'}),
                    ('dense ALS uncompressed', np.asfortranarray(T), {'method': 'als', 'tol_mlsvd': -1}),
                    ('dense strided uncompressed', T_slice, {'tol_mlsvd': -1}),
                    ('dense readonly uncompressed', T_readonly, {'tol_mlsvd': -1}),
                    ('dense diagnostics', T_rect, {'display': 0}),
                    ('dense smart initialization', T, {'initialization': 'smart'}),
                    ('dense smart random initialization', T, {'initialization': 'smart_random'}),
                    ('dense supplied initialization', T, {'initialization': [np.random.random((2, 2)) for _ in shape]}),
                    ('dense float32', T.astype(np.float32), {}),
                    ('dense truncated', T_rect, {'trunc_dims': [2]*order}),
                    ('sparse dGN', sparse, {}),
                    ('sparse diagnostics', sparse, {'display': 0}),
                    ('sparse dGN static CG', sparse, {'inner_method': 'cg_static'}),
                    ('sparse ALS', sparse, {'method': 'als'}),
                    ('out-of-core dGN', [data_path, idxs_path, shape], {}),
                    ('out-of-core ALS', [data_path, idxs_path, shape], {'method': 'als'}),
                ]
                if order > 3:
                    cases.extend([
                        ('dense Tensor Train', T, {'method': 'ttcpd', 'display': 0}),
                        ('dense Tensor Train bi-CG', T, {'method': 'ttcpd', 'bi_method': 'cg'}),
                        ('dense Tensor Train bi-static CG', T, {'method': 'ttcpd', 'bi_method': 'cg_static'}),
                        ('sparse Tensor Train', sparse, {'method': 'ttcpd'}),
                        ('out-of-core Tensor Train', [data_path, idxs_path, shape], {'method': 'ttcpd'}),
                    ])
                done = percent = 0
                total = len(cases)
                print('      0%', end='', flush=True)
                warmed_orders.add(order)

                try:
                    for name, tensor, settings in cases:
                        opts = dict(maxiter=2, cg_maxiter=2, trials=1, epochs=1, display=0, bi_method_maxiter=2, out_of_core_tempdir=directory)
                        opts.update(settings)
                        with open(os.devnull, 'w') as sink, redirect_stdout(sink):
                            cpd(tensor, 2, SimpleNamespace(**opts))
                        advance()
                except:
                    warmed_orders.discard(order)
                    raise
    finally:
        np.random.set_state(rng_state)
        numba.set_num_threads(threads)
