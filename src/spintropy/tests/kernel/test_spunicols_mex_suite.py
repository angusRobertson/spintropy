"""
Tests the sparse unique-column MEX helper. Syntax:

    test_spunicols_mex_suite()

Outputs:

    none - a failed check is recorded, and the test fails once after the body

The test compares spunicols() against a reference unique(A.','rows').' on
empty, zero-column, duplicate-column, NaN, Inf, signed-value, and random
sparse real double matrices.

Translated from test_spunicols_mex_suite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import spunicols
from spintropy.tests.lib.test_true import test_true

pytestmark = pytest.mark.physics


def test_spunicols_mex_suite():
    """spunicols must match the reference unique(A.','rows').' for sparse real double matrices."""

    # Check empty matrices
    A = sps.csc_matrix((0, 0), dtype=np.float64)
    A_ref = local_unique_columns(A)
    test_true(
        'spunicols empty square',
        local_isequal(spunicols(A), A_ref),
        'empty sparse matrices should return an empty sparse matrix',
    )
    A = sps.csc_matrix((0, 5), dtype=np.float64)
    A_ref = local_unique_columns(A)
    test_true(
        'spunicols empty wide',
        local_isequal(spunicols(A), A_ref),
        'zero-row sparse matrices should collapse all empty columns to one column',
    )

    # Check zero-column and all-zero matrices
    A = sps.csc_matrix((4, 0), dtype=np.float64)
    A_ref = local_unique_columns(A)
    test_true(
        'spunicols zero columns',
        local_isequal(spunicols(A), A_ref),
        'zero-column sparse matrices should remain zero-column matrices',
    )
    A = sps.csc_matrix((4, 3), dtype=np.float64)
    A_ref = local_unique_columns(A)
    test_true(
        'spunicols all zero columns',
        local_isequal(spunicols(A), A_ref),
        'all-zero sparse columns should collapse to one sparse column',
    )

    # Check duplicate columns and lexicographic signs
    # DIV: fc091113ca3d0daef5366e
    # fmt: off
    A = sps.csc_matrix(np.array([[ 0,  0,  0, 0,  0,  0],
                                 [ 1,  1, -1, 0, -1,  1],
                                 [ 0,  0,  3, 0,  3,  0],
                                 [-2, -2,  0, 0,  0, -2]], dtype=np.float64))
    # fmt: on
    A_ref = local_unique_columns(A)
    test_true(
        'spunicols duplicate columns',
        local_isequal(spunicols(A), A_ref),
        'duplicate sparse columns should match Matlab unique-column ordering',
    )

    # Check missing-value ordering and NaN duplicate retention
    # fmt: off
    A = sps.csc_matrix(np.array([[      0,       0, np.nan, np.nan,       0],
                                 [ np.inf,  np.inf,      0,      0, -np.inf],
                                 [-np.inf, -np.inf,      1,      1,       1],
                                 [      0,       0,      2,      2,       0]], dtype=np.float64))
    # fmt: on
    A_ref = local_unique_columns(A)
    test_true(
        'spunicols nonfinite values',
        local_isequaln(spunicols(A), A_ref),
        'NaN and Inf ordering must match the Matlab double-transpose reference',
    )

    # Check output sparsity, drawn from the ambient stream as the .m does
    A = local_sprandn(np.random.default_rng(), 30, 40, 0.05)

    # Duplicate eleven columns onto columns 20 to 30, through the same dense
    # round trip the random sweep below uses
    values = A.toarray()
    values[:, 19:30] = values[:, 0:11]
    A = sps.csc_matrix(values)

    # Ask the helper for the unique columns of that matrix
    A_mex = spunicols(A)
    test_true(
        'spunicols sparse output',
        sps.issparse(A_mex),
        'spunicols should return a sparse matrix',
    )

    # Seed the generator the random sweep draws from
    # DIV: 77f68de35cd73a61177bcc
    rng = np.random.default_rng(1729)

    # Check random sparse matrices against the reference
    rand_ok = True
    for n in range(1, 121):
        n_rows = int(rng.integers(1, 80, endpoint=True))
        n_cols = int(rng.integers(1, 70, endpoint=True))
        density = 10 ** (-2.7 + 2.2 * rng.random())
        A = local_sprandn(rng, n_rows, n_cols, density)

        # CSC has no element assignment, so the edits are made on a dense copy
        # and the matrix is rebuilt from it before every use
        # DIV: 3ee1dcff1ed1584c7ae1b7
        values = A.toarray()
        if (n_cols > 1) and (n % 5 == 0):
            values[:, n_cols - 1] = values[:, 0]
        if (n_cols > 2) and (n % 7 == 0):
            values[:, 1] = 0.0
        if n % 11 == 0:
            row_idx = int(rng.integers(1, n_rows, endpoint=True))
            col_idx = int(rng.integers(1, n_cols, endpoint=True))
            values[row_idx - 1, col_idx - 1] = np.nan
        if n % 13 == 0:
            row_idx = int(rng.integers(1, n_rows, endpoint=True))
            col_idx = int(rng.integers(1, n_cols, endpoint=True))
            values[row_idx - 1, col_idx - 1] = np.inf
        A = sps.csc_matrix(values)

        # Compare against the reference expression
        A_ref = local_unique_columns(A)
        if not local_isequaln(spunicols(A), A_ref):
            rand_ok = False
            break

    test_true(
        'spunicols random sparse set',
        rand_ok,
        'random sparse real double matrices should match Matlab unique-column output exactly',
    )


def local_unique_columns(A: sps.spmatrix) -> sps.csc_matrix:
    """The reference expression unique(A.','rows').' for a sparse real double matrix.

    Parameters
    ----------
    A : scipy sparse matrix
        Sparse real double matrix of any shape.

    Returns
    -------
    scipy.sparse.csc_matrix
        The unique columns of A, in ascending lexicographic order.
    """

    # Transpose without conjugation, keep the unique rows, and transpose back
    return sps.csc_matrix(local_unique_rows(A.toarray().T).T)


def local_unique_rows(table: np.ndarray) -> np.ndarray:
    """unique(table,'rows') for a real double two-dimensional array.

    Parameters
    ----------
    table : np.ndarray
        Two-dimensional real double array whose rows are compared.

    Returns
    -------
    np.ndarray
        The unique rows of table, sorted ascending with the first column as
        the primary key.
    """

    # A row-less argument comes straight back with its column count, since
    # there is nothing to sort or to deduplicate
    # DIV: b6526c5ab9495d75e1c932
    n_rows = table.shape[0]
    if n_rows == 0:
        return table.copy()

    # Sort ascending and stably, first column primary, every NaN after every other
    # value; float comparisons are all false for NaN, so each element is keyed instead
    order = sorted(range(n_rows), key=lambda k: local_sort_key(table[k, :]))

    # A row survives when ANY element differs from the row before it, and the first
    # always does; NaN != NaN keeps identical NaN-bearing rows, and zero-width rows collapse
    keep = [order[0]]
    for previous, current in zip(order[:-1], order[1:]):
        if any(before != after for before, after in zip(table[previous, :], table[current, :])):
            keep.append(current)

    return table[keep, :]


def local_sort_key(row: np.ndarray) -> tuple[tuple[int, float], ...]:
    """sortrows ordering key for one row of real doubles.

    Parameters
    ----------
    row : np.ndarray
        One-dimensional real double array.

    Returns
    -------
    tuple
        Per-element (is_missing, value) pairs, which order missing values last.
    """

    # A missing value sorts after every number, and two missing values tie,
    # which is what lets the stable sort fall through to the columns behind
    return tuple((1, 0.0) if math.isnan(value) else (0, float(value)) for value in row)


def local_sprandn(rng: np.random.Generator, n_rows: int, n_cols: int, density: int | float) -> sps.csc_matrix:
    """Random sparse matrix with normally distributed values, drawn from a numpy generator.

    Parameters
    ----------
    rng : np.random.Generator
        Generator supplying both the sparsity pattern and the values.

    n_rows : int
        Number of rows.

    n_cols : int
        Number of columns.

    density : int or float
        Fraction of the elements that carry a stored value.

    Returns
    -------
    scipy.sparse.csc_matrix
        Sparse real double matrix with normally distributed stored values.
    """

    # scipy draws the pattern itself and takes the normal values from a callable
    # DIV: 3c5c9040d75e5733cb689b
    return sps.random(
        n_rows, n_cols, density=density, format='csc', dtype=np.float64, rng=rng, data_rvs=rng.standard_normal
    )


def local_isequal(first: sps.spmatrix | np.ndarray, second: sps.spmatrix | np.ndarray) -> bool:
    """Exact equality of two real matrices, either of which may be sparse.

    Parameters
    ----------
    first : scipy sparse matrix or np.ndarray
        Left comparand.

    second : scipy sparse matrix or np.ndarray
        Right comparand.

    Returns
    -------
    bool
        True when the shapes agree and every element pair is equal.
    """

    # Equality ignores the storage class, so both sides densify
    # DIV: 42b806bb922caccb49a136
    first_dense = first.toarray() if sps.issparse(first) else np.asarray(first)
    second_dense = second.toarray() if sps.issparse(second) else np.asarray(second)

    # Differently shaped arrays are never equal, and this is what separates
    # the m x 0 empty case from the 0 x 1 one
    if first_dense.shape != second_dense.shape:
        return False

    # NaN is not equal to itself
    return bool(np.all(first_dense == second_dense))


def local_isequaln(first: sps.spmatrix | np.ndarray, second: sps.spmatrix | np.ndarray) -> bool:
    """Exact equality of two real matrices, either of which may be sparse, with NaN equal to NaN.

    Parameters
    ----------
    first : scipy sparse matrix or np.ndarray
        Left comparand.

    second : scipy sparse matrix or np.ndarray
        Right comparand.

    Returns
    -------
    bool
        True when the shapes agree and every element pair is equal, with NaN
        treated as equal to NaN.
    """

    # Densify both sides and compare shapes, as local_isequal does
    first_dense = first.toarray() if sps.issparse(first) else np.asarray(first)
    second_dense = second.toarray() if sps.issparse(second) else np.asarray(second)
    if first_dense.shape != second_dense.shape:
        return False

    # The one respect: a NaN in the same place on both sides counts as equal
    matching = (first_dense == second_dense) | (np.isnan(first_dense) & np.isnan(second_dense))
    return bool(np.all(matching))
