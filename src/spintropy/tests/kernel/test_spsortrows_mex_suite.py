"""
Tests the sparse sortrows MEX helper. Syntax:

    test_spsortrows_mex_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test compares spsortrows() against a local sortrows reference on empty,
zero-column, duplicate-row, NaN, Inf, signed-value, and random sparse
real double matrices.

Translated from test_spsortrows_mex_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import spsortrows
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_spsortrows_mex_suite():
    """spsortrows must return the same row permutation as the local sortrows reference."""

    # Check empty matrices
    A = sps.csc_matrix((0, 0))
    idx_ref = local_sortrows_index(A)
    test_true(
        'spsortrows empty square',
        np.array_equal(spsortrows(A), idx_ref),
        'empty sparse matrices should return an empty permutation',
    )
    A = sps.csc_matrix((0, 5))
    idx_ref = local_sortrows_index(A)
    test_true(
        'spsortrows empty tall',
        np.array_equal(spsortrows(A), idx_ref),
        'zero-row sparse matrices should preserve Matlab index shape',
    )

    # Check zero-column matrices
    A = sps.csc_matrix((4, 0))
    idx_ref = local_sortrows_index(A)
    test_true(
        'spsortrows zero columns',
        np.array_equal(spsortrows(A), idx_ref),
        'zero-column sparse matrices should keep the input row order',
    )

    # Check duplicate rows and lexicographic signs
    # fmt: off
    A = sps.csc_matrix(np.array([[0,  1, 0, -2],
                                 [0,  1, 0, -2],
                                 [0, -1, 3,  0],
                                 [0, -1, 2,  9],
                                 [0,  0, 0,  0]], dtype=float))
    # fmt: on
    idx_ref = local_sortrows_index(A)
    test_true(
        'spsortrows duplicate rows',
        np.array_equal(spsortrows(A), idx_ref),
        'duplicate sparse rows should keep Matlab stable ordering',
    )

    # Check missing-value ordering
    # fmt: off
    A = sps.csc_matrix(np.array([[0,  np.nan,  0],
                                 [0,  np.inf,  0],
                                 [0, -np.inf,  1],
                                 [0,       0,  2],
                                 [0,  np.nan, -1]], dtype=float))
    # fmt: on
    idx_ref = local_sortrows_index(A)
    test_true(
        'spsortrows nonfinite values',
        np.array_equal(spsortrows(A), idx_ref, equal_nan=True),
        'NaN and Inf ordering must match Matlab sortrows',
    )

    # DIV: 1cd5e5e63d95552995ddb3
    # Check random sparse matrices against the reference, restoring the
    # global random number generator state afterwards
    rng_state = np.random.get_state()
    try:
        np.random.seed(1729)
        rand_ok = True
        for n in range(1, 81):
            n_rows = np.random.randint(1, 61)
            n_cols = np.random.randint(1, 41)
            density = 10 ** (-2.5 + 2 * np.random.rand())

            # DIV: e011b0096f97b046f27939
            # Draw the random sparse matrix in a format that accepts indexed
            # assignment, because the three edits below alter its sparsity
            A = sps.random(n_rows, n_cols, density=density, format='lil', data_rvs=np.random.standard_normal)
            if n % 7 == 0:
                A[:, 0] = 0
            if n % 11 == 0:
                A[np.random.randint(n_rows), np.random.randint(n_cols)] = np.nan
            if n % 13 == 0:
                A[np.random.randint(n_rows), np.random.randint(n_cols)] = np.inf
            A = A.tocsc()
            idx_ref = local_sortrows_index(A)
            if not np.array_equal(spsortrows(A), idx_ref):
                rand_ok = False
                break
        test_true(
            'spsortrows random sparse set',
            rand_ok,
            'random sparse real double matrices should match Matlab sortrows exactly',
        )
    finally:
        # Restore the global random number generator state
        np.random.set_state(rng_state)


def local_sortrows_index(A: sps.spmatrix) -> np.ndarray:
    """Row permutation that Matlab's sortrows() returns as its second output.

    DIV: 610de318b6f4d9c2285481

    Rows are ordered ascending on the first column, ties falling through to
    the second column and onwards, with NaN placed after every other value
    and equal rows keeping their input order.

    Parameters
    ----------
    A : scipy sparse matrix
        The matrix whose rows are being ordered.

    Returns
    -------
    idx : ndarray of int
        Zero-based row permutation of length A.shape[0].
    """

    # Densify the matrix, because the reference sort compares rows entry by entry
    dense = A.toarray()

    # Sort the row indices on their tuple of column keys; sorted() is stable and
    # tuple comparison is lexicographic, and a matrix with no columns keeps the input order
    keys = [tuple(local_sort_key(value) for value in row) for row in dense]
    order = sorted(range(dense.shape[0]), key=lambda row_index: keys[row_index])

    return np.array(order, dtype=np.intp)


def local_sort_key(value: int | float | np.integer | np.floating) -> tuple[int, float]:
    """Ascending sort key that places NaN after every other value.

    DIV: 48de8b3b1ee2a023539ed6

    Parameters
    ----------
    value : int, float, np.integer or np.floating
        The matrix entry being ordered.

    Returns
    -------
    key : tuple of (int, float)
        Rank first, value second, so that two NaN entries compare equal.
    """

    # NaN sorts last and two NaN entries tie, which no float comparison
    # gives, so the ordering is carried by an explicit rank
    if np.isnan(value):
        return (1, 0.0)

    return (0, float(value))
