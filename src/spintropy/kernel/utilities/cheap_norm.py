"""
The cheapest norm for various representations of matrices. CUDA
stores matrices by rows, NumPy by rows too, MATLAB by columns,
and polyadic objects can only multiply vectors, in which case
Algorithm 2.4 from Higham and Tisseur's paper:

    https://doi.org/10.1137/S0895479899356080

is used. Syntax:

    n = cheap_norm(A, t, itmax)

Parameters:

    A     - a matrix, or a polyadic representation thereof

    t     - (optional) number of probe columns in the poly-
            adic norm estimator, defaults to 1

    itmax - (optional) maximum number of estimator iterati-
            ons, defaults to 5

Outputs:

    n - infinity-norm for GPU arrays, 1-norm for CPU arrays,
        and a lower-bound 1-norm estimate for polyadics

Note: some norms are vastly more expensive than others, this
      function uses the cheapest ones available.

Translated from cheap_norm.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=cheap_norm.m

"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.backend import get_backend, is_gpu
from spintropy import add_citation


@add_citation('Higham2000', 'Block matrix 1-norm estimation')
def cheap_norm(a: Any, t: int = 1, itmax: int = 5) -> float:
    """Returns the cheapest available matrix norm.

    On the CPU, the 1-norm (maximum absolute column sum): dense via
    ``np.linalg.norm(a, 1)``, sparse summed directly from CSC or CSR storage in
    ascending row order, or by ``sps.linalg.norm(a, 1)`` from other storage. On
    the GPU, the **inf-norm** (maximum absolute row sum) instead, which
    is what Spinach returns for a GPU array -- CUDA is row-major,
    so the row sum is the cheap one there. For objects that support only
    matrix-vector products (via ``@``), Algorithm 2.4 of Higham and
    Tisseur is used, which returns a lower bound on the 1-norm.

    Parameters
    ----------
    a : ndarray, scipy sparse matrix, CuPy array, or Polyadic
        The input matrix.

    t : int
        Number of probe columns in the polyadic norm estimator.

    itmax : int
        Maximum number of estimator iterations.

    Returns
    -------
    float
        The 1-norm on the CPU, the inf-norm on the GPU, or a lower-bound
        1-norm estimate for linear-operator objects.
    """

    # Check consistency
    _grumble(a, t, itmax)

    # Inf-norm is best on GPU
    if is_gpu(a):
        bk = get_backend()
        if bk.issparse_any(a):
            return float(abs(a).sum(axis=1).max())
        return float(bk.xp.linalg.norm(a, np.inf))

    # 1-norm is best on CPU
    if sps.issparse(a):
        return _sparse_one_norm(a)
    if isinstance(a, np.ndarray):
        return float(np.linalg.norm(a, 1))

    # Relevant dimensions
    row_dim = a.shape[0]
    col_dim = a.shape[1]

    # Respect small dimensions
    t = min(t, col_dim)

    # Starting matrix
    probes = np.ones((col_dim, t))
    if t > 1:
        for col_idx in range(1, t):
            probes[:, col_idx] = 2 * np.random.randint(0, 2, col_dim) - 1
        for col_idx in range(t):
            sign_pool = np.delete(probes, col_idx, axis=1)
            ntries = 0
            while np.any(np.abs(sign_pool.conj().T @ probes[:, col_idx]) == col_dim):
                probes[:, col_idx] = 2 * np.random.randint(0, 2, col_dim) - 1
                sign_pool = np.delete(probes, col_idx, axis=1)
                ntries = ntries + 1
                if ntries > 100:
                    break
    probes = probes / col_dim

    # Estimator state
    idx_hist: list[int] = []
    idx = np.arange(t)
    idx_best = 0
    est_old = 0.0
    phases = np.zeros((row_dim, t))

    # Iteration loop
    for k in range(1, itmax + 2):
        # Matrix-vector products with the operator
        forward = a @ probes
        col_norms = np.sum(np.abs(forward), axis=0)

        # Extract the current estimate
        best_col = int(np.argmax(col_norms))
        est = float(col_norms[best_col])
        if (est > est_old) or (k == 2):
            if k >= 2:
                idx_best = int(idx[best_col])

        # Stop if the estimate has not improved
        if (k >= 2) and (est <= est_old):
            return est_old

        # Keep track of the best estimate
        est_old = est
        phases_old = phases
        if k > itmax:
            return est_old

        # Phase matrix with the zero convention from the paper
        phases = _matlab_sign(forward)
        phases[phases == 0] = 1

        # Remove redundant sign probes in the real case
        if _isreal(a):
            if np.all(np.any(np.abs(phases_old.conj().T @ phases) == row_dim, axis=0)):
                return est_old
            if t > 1:
                for col_idx in range(t):
                    sign_pool = np.hstack([np.delete(phases, col_idx, axis=1), phases_old])
                    ntries = 0
                    while np.any(np.abs(sign_pool.conj().T @ phases[:, col_idx]) == row_dim):
                        phases[:, col_idx] = 2 * np.random.randint(0, 2, row_dim) - 1
                        sign_pool = np.hstack([np.delete(phases, col_idx, axis=1), phases_old])
                        ntries = ntries + 1
                        if ntries > 100:
                            return est_old

        # Adjoint products with the phase matrix
        adjoint = a.conj().T @ phases
        row_scores = np.max(np.abs(adjoint), axis=1)

        # Stop when the best column has been reached
        if (k >= 2) and (np.max(row_scores) == row_scores[idx_best]):
            return est_old

        # Follow the largest row scores
        idx = np.argsort(-row_scores, kind='stable')

        # Avoid repeated unit-vector probes
        if t > 1:
            seen = np.isin(idx, idx_hist)
            if bool(np.all(np.isin(idx[:t], idx_hist))):
                return est_old
            idx = np.concatenate([idx[~seen], idx[seen]])

        # Assemble the next probe matrix
        probes = np.zeros((col_dim, t))
        for col_idx in range(t):
            probes[idx[col_idx], col_idx] = 1.0
        for entry in idx[:t]:
            if int(entry) not in idx_hist:
                idx_hist.append(int(entry))

    # Return the best lower bound encountered
    return est_old


def _sparse_one_norm(a: Any) -> float:
    """The 1-norm of a scipy sparse matrix.

    Through scipy 1.17 ``sps.linalg.norm`` converted to CSR, took absolute
    values and summed each column with a product by a vector of ones, which
    adds the column's entries to zero in ascending row order. For a canonical
    (sorted and duplicate-free) CSC or CSR matrix in double precision the
    same sums are accumulated here directly, in the same order, without
    scipy's conversions and dispatch, which cost over a hundred microseconds
    a call on a small matrix. Scipy 1.18 sums in another order, so its number
    can differ from this one in the last bits, and this one does not depend
    on the scipy installed. Any other sparse matrix goes through
    ``sps.linalg.norm``.

    Parameters
    ----------
    a : scipy sparse matrix or array
        The input matrix.

    Returns
    -------
    float
        The largest absolute column sum.
    """

    # Canonical double precision compressed storage is summed directly
    # KEEP: 2e5ecdf964b022d9d6e8a8
    if (
        a.format in ('csc', 'csr')
        and a.ndim == 2
        and a.shape[1] > 0
        and a.dtype in (np.float64, np.complex128)
        and a.has_canonical_format
    ):
        # Column of every stored entry, in storage order
        if a.format == 'csr':
            entry_cols = a.indices
        else:
            entry_cols = np.repeat(np.arange(a.shape[1]), a.indptr[1:] - a.indptr[:-1])

        # Absolute column sums, each accumulated in ascending row order, then the largest
        col_sums = np.bincount(entry_cols, weights=np.abs(a.data), minlength=a.shape[1])
        return float(col_sums.max())

    # Any other storage goes through scipy
    return float(sps.linalg.norm(a, 1))


def _isreal(a: Any) -> bool:
    """Realness test that dispatches on Polyadic."""
    from spintropy import Polyadic
    from spintropy.kernel.overloads.polyadic.isreal import isreal as poly_isreal

    if isinstance(a, Polyadic):
        return poly_isreal(a)

    return bool(np.isrealobj(a))


def _matlab_sign(y: np.ndarray) -> np.ndarray:
    """MATLAB-compatible sign function for complex arrays.

    For nonzero elements, returns ``y / abs(y)``. For zero elements,
    returns 0. This matches MATLAB's ``sign()`` behaviour, which
    differs from ``np.sign()`` for complex inputs.

    Parameters
    ----------
    y : np.ndarray
        Input array (real or complex).

    Returns
    -------
    np.ndarray
        Element-wise sign of *y*.
    """
    result = np.zeros_like(y)
    nonzero = y != 0
    result[nonzero] = y[nonzero] / np.abs(y[nonzero])
    return result


def _grumble(a: Any, t: int, itmax: int) -> None:
    """Input validation for cheap_norm.

    Parameters
    ----------
    a : object
        Must be a numeric matrix or an object supporting ``@``.

    t : int
        Number of probe columns; a positive integer.

    itmax : int
        Maximum estimator iteration count; an integer greater than one.
    """

    # Check that the input is a numeric type or has matmul support
    bk = get_backend()
    if not (isinstance(a, np.ndarray) or sps.issparse(a) or bk.is_gpu(a) or hasattr(a, '__matmul__')):
        raise ValueError('A must be a matrix or a polyadic.')

    # Check the probe column count
    if not isinstance(t, (int, np.integer)) or isinstance(t, bool) or t < 1:
        raise ValueError('t must be a positive real integer.')

    # Check the iteration cap
    if not isinstance(itmax, (int, np.integer)) or isinstance(itmax, bool) or itmax < 2:
        raise ValueError('itmax must be a real integer greater than one.')
