"""
Hadamard route to the Frobenius matrix product. Useful as a
replacement for trace(A'*B) because

    trace(A'*B) = hdot(conj(A), B)

and the latter only needs O(n^2) multiplications as compared to
O(n^3) for trace(A'*B). Syntax:

    H = hdot(A, B)

Parameters:

    A, B - matrices of the same size, dense or sparse

Outputs:

    H    - Frobenius inner product of A and B, a scalar

Translated from hdot.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=hdot.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy.kernel.backend import is_gpu, issparse_any, to_gpu


def hdot(
    a: np.ndarray | sps.spmatrix,
    b: np.ndarray | sps.spmatrix,
) -> complex:
    """Compute the Hadamard (element-wise) dot product of two matrices.

    Returns ``sum(conj(A) * B)`` over all elements, which equals
    ``trace(A.conj().T @ B)`` but is computed in O(n^2) time instead
    of O(n^3). When either operand is a two-dimensional sparse matrix,
    the sum runs over the stored entries of a sparse operand only, read
    from its own arrays; a CSR, CSC or COO operand against a dense one
    builds no other matrix.

    Parameters
    ----------
    a : ndarray or scipy sparse matrix
        First input matrix.
    b : ndarray or scipy sparse matrix
        Second input matrix, must have the same shape as ``a``.

    Returns
    -------
    scalar
        The Hadamard dot product (a complex or real number).
    """

    # Check consistency
    _grumble(a, b)

    # Sparse case: the elementwise product of conj(A) and B is zero wherever a sparse operand stores nothing
    if (issparse_any(a) or issparse_any(b)) and a.ndim == 2:
        # Read the stored entries of a sparse operand, the sparser one if both are
        a_is_stored = issparse_any(a) and not (issparse_any(b) and b.nnz < a.nnz)
        stored, other = (a, b) if a_is_stored else (b, a)

        # Row and column of each stored entry, from the operand's own format, a device one read on the device
        # DIV: 18599ed67744046a3cc235
        if is_gpu(stored):
            stored = stored.tocoo()
            rows, cols = stored.row, stored.col
        elif stored.format == 'csr':
            pointers = stored.indptr
            rows = np.repeat(np.arange(stored.shape[0]), pointers[1:] - pointers[:-1])
            cols = stored.indices
        elif stored.format == 'csc':
            pointers = stored.indptr
            rows = stored.indices
            cols = np.repeat(np.arange(stored.shape[1]), pointers[1:] - pointers[:-1])
        else:
            stored = stored.tocoo()
            rows, cols = stored.row, stored.col

        # The other operand at those entries, a sparse one's duplicates summed
        stored_values = stored.data
        if is_gpu(stored) or is_gpu(other):
            # On the device, where the stored entries move and a sparse other operand is densified
            # DIV: 18599ed67744046a3cc235
            rows, cols, stored_values, other = to_gpu(rows), to_gpu(cols), to_gpu(stored_values), to_gpu(other)
            if issparse_any(other):
                other = other.toarray()
            gathered = other[rows, cols]
        elif not sps.issparse(other):
            gathered = np.asarray(other)[rows, cols]
        elif rows.size == 0:
            gathered = np.zeros(0, dtype=other.dtype)
        else:
            if other.format not in ('csr', 'csc'):
                other = other.tocsr()
            gathered = np.asarray(other[rows, cols]).ravel()

        # Sum the products: np.vdot conjugates its first argument, which holds A's values
        if a_is_stored:
            h = np.vdot(stored_values, gathered)
        else:
            # KEEP: 1a63d9f0b8e527c4ad0f6b
            h = np.vdot(gathered, stored_values)

    elif sps.issparse(a):
        # A sparse array of another dimension: scipy's element-wise product
        h = a.conj().multiply(b).sum()
    elif sps.issparse(b):
        # The same, with the sparse operand second
        h = b.multiply(np.conj(a)).sum()
    else:
        # A host operand beside a device one joins it on the device
        # DIV: 18599ed67744046a3cc235
        if is_gpu(a) or is_gpu(b):
            a, b = to_gpu(a), to_gpu(b)

        # Dense case: use numpy element-wise multiply
        # KEEP: 2ddeaab060e68723af3a43
        h = np.sum(np.multiply(np.conj(a), b))

    return h


def _grumble(
    a: np.ndarray | sps.spmatrix,
    b: np.ndarray | sps.spmatrix,
) -> None:
    """Input validation for hdot.

    Parameters
    ----------
    a : ndarray or scipy sparse matrix
        First input matrix.
    b : ndarray or scipy sparse matrix
        Second input matrix.
    """

    # Check that both inputs are numeric
    if not (isinstance(a, np.ndarray) or issparse_any(a) or is_gpu(a)):
        raise ValueError('both inputs must be numeric.')
    if not (isinstance(b, np.ndarray) or issparse_any(b) or is_gpu(b)):
        raise ValueError('both inputs must be numeric.')

    # Check that dimensions match
    if a.shape != b.shape:
        raise ValueError('the two inputs must have identical dimensions.')
