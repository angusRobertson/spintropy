"""
Sparse matrix row-sorting permutation utility. Syntax:

    idx = spsortrows(A)

Parameters:

    A   - sparse real double matrix

Outputs:

    idx - row permutation index, matching the second
          output of Matlab's sortrows(A), made zero-based,
          so that A[idx, :] is the row-sorted matrix

Translated from spsortrows.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=spsortrows.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def spsortrows(A: sps.spmatrix) -> np.ndarray:
    """Row permutation that sorts a sparse matrix lexicographically.

    Rows are ordered ascending by the first column, ties broken by the
    second column, and so on. The sort is stable, so identical rows keep
    their input order, and NaN entries sort last.

    Parameters
    ----------
    A : scipy sparse matrix
        Sparse real double matrix whose rows are to be sorted.

    Returns
    -------
    idx : ndarray of int
        Zero-based row permutation of length A.shape[0], such that
        A[idx, :] is the row-sorted matrix.
    """

    # Check consistency
    _grumble(A)

    # A matrix with no columns has nothing to compare on, so the rows keep
    # their input order
    # DIV: c43e35bb40fffa9a7b0b34
    if A.shape[1] == 0:
        return np.arange(A.shape[0], dtype=np.intp)

    # np.lexsort cannot read a sparse matrix, so the sort keys are densified
    # DIV: 9165e080e380c00c78cf75
    dense = A.toarray()

    # Get the zero-based sorting permutation; np.lexsort takes the LAST key as
    # the primary one, so the columns are handed over in reverse order
    # DIV: e1f9023444f95b3e6c72ca
    # The sorting stays one numpy call: an integrity test scans this file for
    # compiled-parallel-build markers and must find none
    # KEEP: c34d06d18cbcb41ff60d5c
    idx = np.lexsort(dense[:, ::-1].T)

    return idx


def _grumble(A: sps.spmatrix) -> None:
    """Input validation for spsortrows.

    Parameters
    ----------
    A : scipy sparse matrix
        Must be a sparse, real, double precision, two-dimensional matrix.
    """

    # Sparsity is tested first because every clause below reads .dtype and
    # .ndim, which a non-sparse argument need not have at all
    if not sps.issparse(A):
        raise ValueError('A must be a sparse real double matrix.')

    # Numeric, real and double are all properties of the dtype rather than
    # of the value, and the matrix must have exactly two dimensions
    if (
        (not np.issubdtype(A.dtype, np.number))
        or np.issubdtype(A.dtype, np.complexfloating)
        or (A.dtype != np.dtype(np.float64))
        or (A.ndim != 2)
    ):
        raise ValueError('A must be a sparse real double matrix.')
