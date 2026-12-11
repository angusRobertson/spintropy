"""
Number of non-zeroes in all kernels of the polyadic. Syntax:

    answer = nnz(p)

Parameters:

    p - a Polyadic object

Outputs:

    answer - an integer number

Translated from @polyadic/nnz.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/nnz.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps

if TYPE_CHECKING:
    from spintropy import Opium, Polyadic


def nnz(p: Polyadic) -> int:
    """Count non-zero elements in all cores, prefixes, and suffixes.

    Parameters
    ----------
    p : Polyadic
        A Polyadic object.

    Returns
    -------
    int
        Total number of non-zero elements stored in the polyadic.
    """
    # Start from zero
    answer = 0

    # Loop over cores
    for n in range(len(p.cores)):
        for k in range(len(p.cores[n])):
            if callable(p.cores[n][k]):
                answer += 1
            else:
                answer += _nnz_element(p.cores[n][k])

    # Loop over prefix
    for n in range(len(p.prefix)):
        answer += _nnz_element(p.prefix[n])

    # Loop over suffix
    for n in range(len(p.suffix)):
        answer += _nnz_element(p.suffix[n])

    return answer


def _nnz_element(obj: np.ndarray | sps.spmatrix | Polyadic | Opium | complex) -> int:
    """Count non-zeros in a single element (matrix, sparse, Polyadic or Opium)."""
    from spintropy import Opium, Polyadic

    if isinstance(obj, Polyadic):
        return nnz(obj)
    if isinstance(obj, Opium):
        return obj.nnz()
    if sps.issparse(obj):
        return _sparse_nonzeros(obj)
    if isinstance(obj, np.ndarray):
        return int(np.count_nonzero(obj))
    # Scalar
    return 0 if obj == 0 else 1


def _sparse_nonzeros(matrix: sps.spmatrix | sps.sparray) -> int:
    """The non-zero elements of a SciPy sparse matrix, as MATLAB's nnz counts them: a stored zero is not counted,
    duplicate entries count once as their sum, and the caller's matrix is left as it was stored."""

    # A matrix in canonical form stores each element at most once, so its stored values are its elements
    # KEEP: d95e23d17f3da9751603f5
    if getattr(matrix, 'has_canonical_format', False):
        return int(np.count_nonzero(matrix.data))

    # SciPy sorts and sums a matrix in place before it counts, so any other matrix is counted on a copy
    return int(matrix.copy().count_nonzero())
