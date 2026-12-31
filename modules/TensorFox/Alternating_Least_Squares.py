"""
Alternating Least Squares Module
================================
This module implement the Alternating Least Squares algorithm.
"""

# Python modules
import numpy as np
import time
from numpy import inf, mean, copy, concatenate, empty, float64, dot
from numpy.linalg import norm, pinv

# Tensor Fox modules
import TensorFox.Auxiliar as aux
import TensorFox.Conversion as cnv
import TensorFox.MultilinearAlgebra as mlinalg


def als(T, factors, R, options, is_bicpd=False):
    """
    This function uses the ALS method to compute an approximation of T with rank R. 

    Parameters
    ----------
    T : float array

    factors : list of float 2-D array
        The factor matrices to be used as starting point.

    R : int.
        The desired rank. Not used, but kept for reference. The rank can be inferred from the factors.

    options : class
        See the function cpd for more information about the options available.
    
    Returns
    -------
    factors : list of float 2-D array
        The factor matrices of the CPD of T.

    step_sizes : float 1-D array
        Distance between the computed points at each iteration.

    errors : float 1-D array
        Error of the computed approximating tensor at each iteration. 

    improv : float 1-D array
        Improvement of the error at each iteration. More precisely, the difference between the relative error of the
        current iteration and the previous one.

    gradients : float 1-D array
        Gradient of the error function at each iteration.

    stop : 0, 1, 2, 3, 4, 5, 6 or 7
        This value indicates why the function stopped. See the function dGN for more details.

    is_bicpd : bool
        It is True when this function was called from the Tensor Train computation.
    """  

    # INITIALIZE RELEVANT VARIABLES 
    
    # Extract all relevant variables from the class of options.
    maxiter = options.maxiter
    tol = options.tol
    tol_step = options.tol_step
    tol_improv = options.tol_improv
    tol_grad = options.tol_grad
    symm = options.symm
    nonnegative = options.nonnegative
    display = options.display
    factors_norm = options.factors_norm
    profile = options.profile

    if is_bicpd:
        maxiter = options.bi_method_parameters[1]
        tol = options.bi_method_parameters[2]

    # Verify if some factor should be fixed or not. This only happens when the bicpd function was called.
    L = len(factors)
    fix_mode = -1
    orig_factors = [[] for l in range(L)]
    for l in range(L):            
        if type(factors[l]) == list:
            fix_mode = l
            orig_factors[l] = factors[l][0].copy()
            factors[l] = factors[l][0]
                
    # Set the other variables.
    if profile:
        start = time.time()
    if not (T.flags.c_contiguous or T.flags.f_contiguous):
        T = np.ascontiguousarray(T)
    Tsize = norm(T)
    error = 1
    best_error = inf
    stop = 5
    const = 1 + int(maxiter/10)
                               
    # INITIALIZE RELEVANT ARRAYS
    
    x = concatenate([factors[l].flatten('F') for l in range(L)])
    step_sizes = empty(maxiter)
    errors = empty(maxiter)
    improv = empty(maxiter)
    gradients = empty(maxiter)
    best_factors = [copy(factors[l]) for l in range(L)]

    if profile:
        end = time.time()
        print(f"    [profile] ALS preparation: {round(end - start, 7)} seconds | RAM: {aux.memory_usage():.3f} GiB")

    if display > 1:
        if display == 4:
            print('   ',
                  '{:^9}'.format('Iteration'),
                  '| {:^11}'.format('Rel error'),
                  '| {:^11}'.format('Step size'),
                  '| {:^11}'.format('Improvement'),
                  '| {:^11}'.format('norm(grad)'))
        else:
            print('   ',
                  '{:^9}'.format('Iteration'),
                  '| {:^9}'.format('Rel error'),
                  '| {:^11}'.format('Step size'),
                  '| {:^10}'.format('Improvement'),
                  '| {:^10}'.format('norm(grad)'))               
    
    # START ALS ITERATIONS
    
    for it in range(maxiter):      
        # Keep the previous value of x and error to compare with the new ones in the next iteration.
        old_x = x
        old_error = error
                       
        # ALS iteration call.
        if profile:
            start = time.time()
        factors = als_iteration(T, factors, fix_mode)
        x = concatenate([factors[l].flatten('F') for l in range(L)])
                                     
        # Transform factors.
        factors = cnv.transform(factors, symm, nonnegative, factors_norm)
        # Some mode may be fixed when the bicpd is called.
        if L == 3:
            for l in range(L):
                if fix_mode == l:
                    factors[l] = copy(orig_factors[l])
        if profile:
            end = time.time()
            print(f"    [profile] ALS factor update iteration {it+1}: {round(end - start, 7)} seconds | RAM: {aux.memory_usage():.3f} GiB")
                                          
        # Compute error.
        if profile:
            start = time.time()
        error = cnv.dense_cpd_error(T, factors) / Tsize
        if profile:
            end = time.time()
            print(f"    [profile] ALS error iteration {it+1}: {round(end - start, 7)} seconds | RAM: {aux.memory_usage():.3f} GiB")

        # Update best solution.
        if error < best_error:
            best_error = error
            for l in range(L):
                best_factors[l] = copy(factors[l])
                           
        # Save relevant information about the current iteration.
        step_sizes[it] = norm(x - old_x)
        errors[it] = error
        gradients[it] = np.abs(old_error - error)/step_sizes[it]
        if it == 0:
            improv[it] = errors[it]
        else:
            improv[it] = np.abs(errors[it-1] - errors[it])

        # Show information about current iteration.
        if display > 1:
            if display == 4:
                print('    ',
                      '{:^8}'.format(it + 1),
                      '| {:^10.5e}'.format(errors[it]),
                      '| {:^10.5e}'.format(step_sizes[it]),
                      '| {:^10.5e}'.format(improv[it]),
                      '| {:^11.5e}'.format(gradients[it]))
            else:
                print('   ',
                      '{:^9}'.format(it + 1),
                      '| {:^9.2e}'.format(errors[it]),
                      '| {:^11.2e}'.format(step_sizes[it]),
                      '| {:^11.2e}'.format(improv[it]),
                      '| {:^10.2e}'.format(gradients[it]))

        # Stopping conditions.
        if it > 1:
            if errors[it] < tol:
                stop = 0
                break
            if step_sizes[it] < tol_step:
                stop = 1
                break
            if improv[it] < tol_improv:
                stop = 2
                break
            if gradients[it] < tol_grad:
                stop = 3
                break
            if it > 2*const and it % const == 0:
                # Let const=1+int(maxiter/10). Comparing the average errors of const consecutive iterations prevents
                # the program to continue iterating when the error starts to oscillate without decreasing.
                mean1 = mean(errors[it - 2 * const: it - const])
                mean2 = mean(errors[it - const: it])
                if mean1 - mean2 <= tol_improv:
                    stop = 4
                    break
                # If the average improvements is too small compared to the average errors, the program stops.
                mean3 = mean(improv[it - const: it])
                if mean3 < 1e-3 * mean2:
                    stop = 7
                    break
            # Prevent blow ups.
            if error > max(1, Tsize ** 2) / (1e-16 + tol):
                stop = 6
                break
    
    # SAVE LAST COMPUTED INFORMATION
    
    errors = errors[0: it+1]
    step_sizes = step_sizes[0: it+1]
    improv = improv[0: it+1]
    gradients = gradients[0: it+1]
    
    return best_factors, step_sizes, errors, improv, gradients, stop


def als_iteration(T, factors, fix_mode):
    """
    Computes one ALS iteration by contracting two groups of modes of T. The factors are updated sequentially, and the 
    contraction associated with each group is reused throughout its updates. The Gram matrix of a Khatri-Rao product is 
    computed as the Hadamard product of the individual Gram matrices.

    Parameters
    ----------
    T : float array
        The tensor to be approximated.

    factors : list of float 2-D arrays
        The current factor matrices.

    fix_mode : int
        Index of the fixed factor, or -1 if all factors are updated.

    Returns
    -------
    factors : list of float 2-D arrays
        The updated factor matrices.
    """

    L = len(factors)
    R = factors[0].shape[1]
    dims = T.shape

    # Choose a split that minimizes the largest product of dimensions, without changing the update order.
    split = min(range(1, L), key=lambda k: (max(mlinalg.multiply_dims(dims[:k]), mlinalg.multiply_dims(dims[k:])), abs(k-L//2)))    
    order = 'F' if T.flags.f_contiguous and not T.flags.c_contiguous else 'C'
    M = T.reshape(mlinalg.multiply_dims(dims[:split]), mlinalg.multiply_dims(dims[split:]), order=order)
    grams = [dot(W.T, W) for W in factors]

    for group, other in [(range(split), range(split, L)), (range(split, L), range(split))]:
        if len(group) == 1 and group[0] == fix_mode:
            continue

        # Contract with the factors outside the current group, which do not change during these updates.
        modes = list(other) if order == 'C' else list(reversed(other))
        K = factors[modes[0]]
        for l in modes[1:]:
            K = (K[:, None, :] * factors[l][None, :, :]).reshape(-1, R)
        P = dot(M, K) if group[0] == 0 else dot(M.T, K)
        del K
        P = P.reshape(tuple(dims[l] for l in group) + (R,), order=order)

        # Update the factors in the current group in the original ALS order.
        size = len(group)
        for i, l in enumerate(group):
            if l == fix_mode:
                continue
            if size == 1:
                N = P
            else:
                args = [P, list(range(size)) + [size]]
                for j, ll in enumerate(group):
                    if j != i:
                        args.extend([factors[ll], [j, size]])
                args.append([i, size])
                N = np.einsum(*args, optimize=True)

            G = np.ones((R, R))
            for ll in range(L):
                if ll != l:
                    G *= grams[ll]
            factors[l] = dot(N, pinv(G))
            grams[l] = dot(factors[l].T, factors[l])

        del N, P

        if size > 1:
            del args

    return factors
