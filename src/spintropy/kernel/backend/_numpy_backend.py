"""
NumPy/SciPy backend (default, always available).

This is the CPU backend that wraps standard NumPy and SciPy
operations. All transfer functions are no-ops since data is
already on CPU. This backend is always active unless the user
explicitly enables GPU via sys['enable'] = ['gpu'].

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.linalg as sla


class NumpyBackend:
    """CPU backend using NumPy and SciPy."""

    name = 'cpu'

    # Array namespace (for xp.zeros, xp.eye, xp.abs, etc.)
    xp = np

    # Sparse namespace (for sparse.csc_matrix, sparse.kron, etc.)
    sparse = sps

    # Linear algebra
    expm = staticmethod(sla.expm)

    # No cuSPARSE on the CPU, so no class of its errors
    cusparse_error = None

    def to_gpu(self, x: np.ndarray | sps.spmatrix | object) -> np.ndarray | sps.spmatrix | object:
        """No-op on CPU backend. Returns x unchanged."""
        return x

    def to_cpu(self, x: np.ndarray | sps.spmatrix | object) -> np.ndarray | sps.spmatrix | object:
        """No-op on CPU backend. Returns x unchanged."""
        return x

    def is_gpu(self, x: object) -> bool:
        """Always False on CPU backend."""
        return False

    def issparse_any(self, x: object) -> bool:
        """Check if x is a SciPy sparse matrix."""
        return sps.issparse(x)

    def get_nnz(self, x: np.ndarray | sps.spmatrix) -> int:
        """Return number of nonzero elements for sparse or dense arrays."""
        if sps.issparse(x):
            return x.nnz
        return int(np.count_nonzero(x))

    def auto_densify(
        self, x: np.ndarray | sps.spmatrix, threshold: int | float | np.integer | np.floating = 0.3
    ) -> np.ndarray | sps.spmatrix:
        """Convert sparse to dense if density exceeds threshold.

        No-op for dense arrays. Avoids sparse format overhead for
        matrices that are effectively dense (e.g. after propagator
        squaring).

        Parameters
        ----------
        x : array or sparse matrix
            Input array.
        threshold : float
            Density threshold (0 to 1). Default 0.3.

        Returns
        -------
        array or sparse matrix
            Dense array if density exceeds threshold, otherwise unchanged.
        """
        if sps.issparse(x) and x.nnz > 0:
            numel = x.shape[0] * x.shape[1]
            if numel > 0 and x.nnz / numel > threshold:
                return x.toarray()
        return x
