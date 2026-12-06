"""Small, reproducible tensors and independent numerical references."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import tempfile
import numpy as np
import TensorFox as tfx

HERE = Path(__file__).resolve().parent


def options(**kwargs):
    defaults = dict(num_threads=1, display=0, maxiter=100)
    defaults.update(kwargs)
    return tfx.make_options(SimpleNamespace(**defaults))


def reconstruct(factors):
    """Reference CPD using only NumPy outer products, not Tensor Fox."""
    result = np.zeros(tuple(a.shape[0] for a in factors), dtype=np.float64)
    for r in range(factors[0].shape[1]):
        term = np.asarray(factors[0][:, r], dtype=np.float64)
        for a in factors[1:]:
            term = np.multiply.outer(term, np.asarray(a[:, r], dtype=np.float64))
        result += term
    return result


def rank_tensor(dims, rank=2, seed=17):
    rng = np.random.default_rng(seed)
    factors = [np.linalg.qr(rng.normal(size=(n, rank)))[0] for n in dims]
    return reconstruct(factors), factors


def assert_cpd(case, T, factors, output, rank, target=None, error_atol=2e-10):
    case.assertEqual(len(factors), T.ndim)
    for n, a in zip(T.shape, factors):
        case.assertEqual(a.shape, (n, rank))
        case.assertTrue(np.isfinite(a).all())
    error = np.linalg.norm(T - reconstruct(factors)) / np.linalg.norm(T)
    case.assertTrue(np.isfinite(output.rel_error))
    case.assertGreaterEqual(output.rel_error, 0)
    np.testing.assert_allclose(output.rel_error, error, atol=error_atol, rtol=1e-7)
    np.testing.assert_allclose(output.accuracy, max(0, 100*(1-output.rel_error)), atol=1e-10)
    if target is not None:
        case.assertLess(error, target)
    return error


def sparse_fixture():
    data, idxs, dims = (np.load(HERE / f'sparse_{key}.npy', allow_pickle=False)
                        for key in ('data', 'idxs', 'dims'))
    T = np.zeros(tuple(dims))
    T[tuple(idxs.T)] = data
    return data, idxs, dims, T


@contextmanager
def mapped(array):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'array.npy'
        np.save(path, array)
        a = np.load(path, mmap_mode='r', allow_pickle=False)
        try:
            yield a
        finally:
            a._mmap.close()


@contextmanager
def order_progress(case, order):
    """Report an order before running it; keep all its subtests together."""
    result = case._outcome.result
    report = hasattr(result, 'start_order')
    if report:
        result.start_order(order)
    try:
        with case.subTest(order=order):
            yield
    finally:
        if report:
            result.finish_order()
