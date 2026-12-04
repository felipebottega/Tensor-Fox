def my_function():
    """
    >>> import numpy as np
    >>> import TensorFox as tfx
    >>> from pathlib import Path
    >>> from contextlib import redirect_stdout
    >>> from io import StringIO
    
    Generate sparse tensor.
    >>> dims = [10, 10, 10, 10]
    >>> R = 5 
    >>> nnz = 10
    >>> while True:
    ...     data, idxs, dims, factors = tfx.gen_rand_sparse_tensor(dims, R, nnz)
    ...     if len(data) > 0:
    ...         break
    >>> T = [data, idxs, dims]
    
    Compute the CPD of the tensor.
    >>> class options:
    ...     method = 'dGN'
    >>> best_error = 1
    >>> for i in range(10):
    ...     factors, output = tfx.cpd(T, R, options)
    ...     if output.rel_error < best_error:
    ...         best_error = output.rel_error
    ...         best_factors = factors
    
     Generate the coordinate (dense) format of the approximation.
    >>> T_approx = tfx.cpd2tens(best_factors)

    Generate the dense format from the sparse representation.
    >>> T_dense = tfx.sparse2dense(data, idxs, dims)

    Compute the error.
    >>> rel_error = np.linalg.norm(T_dense - T_approx)/np.linalg.norm(T_dense)
    >>> print('|T - T_approx|/|T| < 1e-4', rel_error < 1e-4)
    |T - T_approx|/|T| < 1e-4 True
    
    Check consistency of standard routines for all orders.
    >>> R = 5
    >>> results = []
    >>> for L in range(3, 13):
    ...     n = 3
    ...     nnz = 3
    ...     dims = L * [n]
    ...     result = False
    ...     for t in range(10):
    ...         while True:
    ...             data, idxs, dims, factors = tfx.gen_rand_sparse_tensor(dims, R, nnz)
    ...             if len(data) > 0:
    ...                 break
    ...         T_sparse = [data, idxs, dims]
    ...         factors_tfx, output = tfx.cpd(T_sparse, R)
    ...         if output.rel_error < 1e-2:
    ...             result = True
    ...             break
    ...     results.append(result)
    >>> print(results)
    [True, True, True, True, True, True, True, True, True, True]

    Check the out-of-core MLSVD with a sparse tensor stored in .npy files.
    >>> test_dir = Path(__file__).resolve().parent
    >>> data = np.load(test_dir / 'sparse_data.npy', mmap_mode='r')
    >>> idxs = np.load(test_dir / 'sparse_idxs.npy', mmap_mode='r')
    >>> dims = np.load(test_dir / 'sparse_dims.npy')
    >>> R = 1
    >>> print(isinstance(data, np.memmap) and isinstance(idxs, np.memmap))
    True
    >>> class options:
    ...     method = 'dGN'
    ...     display = 1
    ...     initialization = 'smart'
    ...     maxiter = 70
    >>> messages = StringIO()
    >>> with redirect_stdout(messages):
    ...     factors, output = tfx.cpd([data, idxs, dims], R, options)
    >>> print('out-of-core / memory-mapped' in messages.getvalue() and 'nnz = 18' in messages.getvalue())
    True
    >>> T = tfx.sparse2dense(data, idxs, dims)
    >>> error = np.linalg.norm(T - tfx.cpd2tens(factors)) / np.linalg.norm(T)
    >>> print(error < 1e-3)
    True
    >>> print(abs(output.rel_error - error) < 1e-3)
    True
    """

    return 