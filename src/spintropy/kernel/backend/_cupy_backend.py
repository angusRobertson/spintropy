"""
CuPy/cupyx.scipy backend (optional, requires NVIDIA GPU).

This is the GPU backend that wraps CuPy and cupyx.scipy operations.
It is only loaded when the user enables GPU via sys['enable'] = ['gpu']
and CuPy is installed. Transfer functions handle conversion between
NumPy/SciPy (CPU) and CuPy/cupyx.scipy (GPU) array types.

Key design decisions:
- SciPy CSC sparse matrices are converted to CSR during upload
  because CuPy has full CSR support but only partial CSC support.
- Dense arrays are transferred via cupy.asarray() / cupy.asnumpy().
- Sparse arrays are transferred via cupyx constructors / .get().
- Lists of arrays are transferred element-by-element.

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

# Guarded CuPy import
try:
    import cupy
    import cupyx.scipy.sparse
    import cupyx.scipy.linalg

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False


class CupyBackend:
    """GPU backend using CuPy and cupyx.scipy."""

    name = 'gpu'

    def __init__(self) -> None:
        if not HAS_CUPY:
            raise ImportError('CuPy is required for GPU support. Install with: pip install spintropy[gpu]')
        self.xp = cupy
        self.sparse = cupyx.scipy.sparse

    @property
    def out_of_memory_error(self) -> type[Exception]:
        """The class of the device's out-of-memory error, which a sparse product's caller may need to catch."""
        return cupy.cuda.memory.OutOfMemoryError

    @property
    def cusparse_error(self) -> type[Exception] | None:
        """The class of cuSPARSE's errors, whose status a sparse product's caller may need to read.

        It is imported when it is first asked for, as CuPy imports cuSPARSE's binding itself,
        so that a CuPy whose cuSPARSE binding does not load still gives a working backend. It
        is None when the binding does not load, since then no cuSPARSE error can be raised.
        """
        try:
            from cupy_backends.cuda.libs.cusparse import CuSparseError
        except ImportError:
            return None
        return CuSparseError

    @staticmethod
    def expm(A: np.ndarray) -> np.ndarray:
        """GPU matrix exponential via cupyx.scipy.linalg.expm."""
        return cupyx.scipy.linalg.expm(A)

    def to_gpu(self, x: np.ndarray | sps.spmatrix | list) -> object:
        """Transfer x to GPU.

        Handles:
        - CuPy arrays (no-op)
        - NumPy dense arrays -> cupy.asarray()
        - SciPy sparse matrices -> cupyx.scipy.sparse.csr_matrix()
          (CSC is converted to CSR for full CuPy support)
        - Lists of arrays (element-by-element transfer)
        - Scalars and other types (returned unchanged)

        Parameters
        ----------
        x : array_like
            Array to transfer.

        Returns
        -------
        CuPy array or sparse matrix
            The input on GPU.
        """
        # Already on GPU
        if isinstance(x, cupy.ndarray):
            return x
        if cupyx.scipy.sparse.issparse(x):
            return x

        # SciPy sparse -> CuPy CSR
        if sps.issparse(x):
            csr = x.tocsr() if not sps.isspmatrix_csr(x) else x
            return cupyx.scipy.sparse.csr_matrix(csr)

        # NumPy dense -> CuPy dense
        if isinstance(x, np.ndarray):
            return cupy.asarray(x)

        # List of arrays
        if isinstance(x, list):
            return [self.to_gpu(xi) for xi in x]

        # Scalar or other type: return unchanged
        return x

    def to_cpu(self, x: object) -> np.ndarray | sps.spmatrix | list:
        """Transfer x from GPU to CPU.

        Handles:
        - CuPy dense arrays -> numpy via cupy.asnumpy()
        - CuPy sparse matrices -> SciPy sparse via .get()
        - Lists of arrays (element-by-element transfer)
        - CPU arrays and scalars (returned unchanged)

        Parameters
        ----------
        x : array_like
            Array to transfer.

        Returns
        -------
        numpy array or SciPy sparse matrix
            The input on CPU.
        """
        # CuPy dense -> NumPy
        if isinstance(x, cupy.ndarray):
            return cupy.asnumpy(x)

        # CuPy sparse -> SciPy sparse
        if cupyx.scipy.sparse.issparse(x):
            return x.get()

        # List of arrays
        if isinstance(x, list):
            return [self.to_cpu(xi) for xi in x]

        # Already on CPU
        return x

    def is_gpu(self, x: object) -> bool:
        """Check if x is a CuPy array (dense or sparse).

        Parameters
        ----------
        x : array_like
            Array to check.

        Returns
        -------
        bool
            True if x is on GPU.
        """
        if isinstance(x, cupy.ndarray):
            return True
        if cupyx.scipy.sparse.issparse(x):
            return True
        return False

    def issparse_any(self, x: object) -> bool:
        """Check if x is sparse (SciPy or CuPy).

        Parameters
        ----------
        x : array_like
            Array to check.

        Returns
        -------
        bool
            True if x is a sparse matrix of any backend.
        """
        if sps.issparse(x):
            return True
        if cupyx.scipy.sparse.issparse(x):
            return True
        return False

    def get_nnz(self, x: np.ndarray | sps.spmatrix | object) -> int:
        """Return number of nonzero elements.

        Parameters
        ----------
        x : array_like
            Dense or sparse array (CPU or GPU).

        Returns
        -------
        int
            Number of nonzero elements.
        """
        if self.issparse_any(x):
            return x.nnz
        if isinstance(x, cupy.ndarray):
            return int(cupy.count_nonzero(x))
        return int(np.count_nonzero(x))

    def auto_densify(self, x: object, threshold: int | float | np.integer | np.floating = 0.3) -> object:
        """Convert sparse to dense on GPU if density exceeds threshold.

        Parameters
        ----------
        x : array_like
            Input array (GPU sparse or dense).
        threshold : float
            Density threshold (0 to 1). Default 0.3.

        Returns
        -------
        array_like
            Dense CuPy array if density exceeds threshold, otherwise unchanged.
        """
        if self.issparse_any(x) and x.nnz > 0:
            numel = x.shape[0] * x.shape[1]
            if numel > 0 and x.nnz / numel > threshold:
                return x.toarray()
        return x
