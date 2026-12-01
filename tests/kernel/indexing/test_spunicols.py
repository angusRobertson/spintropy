"""Contract tests for spunicols().

spunicols.m is one line, A=unique(A.','rows').', and its compiled MEX does the
same work on the stored entries of the sparse matrix: a stable lexicographic
sort of the columns, with the first row as the primary key and NaN after every
other value, and then the first column of each run of equal columns, where a
NaN is never equal to anything. The expected matrices below are derived by
hand from that definition, and the random sweep compares spunicols() with
reference_unique_columns(), a dense transcription of the same definition that
shares no code with it.

spunicols() works on the stored entries and never densifies its argument,
which matters for the 262144 x 262144 coefficient matrices that symmetry()
hands it for an 18-spin system. The test with 2**60 rows pins the sparse
path: its dense form is larger than any address space.

The last test takes its expected matrices from MATLAB itself: each is what
MATLAB R2025b returned for unique(A.','rows').' on the same sparse input,
with no Spinach on the path.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import spunicols


def reference_unique_columns(matrix):
    """unique(A.','rows').' on a dense copy, written from the definition.

    The columns are sorted stably by a key that puts NaN after every number
    and lets two NaN tie, and a column is dropped when it equals the column
    before it in that order element for element, where NaN equals nothing.
    """
    dense = matrix.toarray()
    n_rows, n_cols = dense.shape
    if n_cols == 0:
        return dense
    columns = [dense[:, k] for k in range(n_cols)]
    order = sorted(range(n_cols), key=lambda k: tuple((1, 0.0) if math.isnan(v) else (0, v) for v in columns[k]))
    kept = [order[0]]
    for previous, current in zip(order[:-1], order[1:]):
        if any(a != b for a, b in zip(columns[previous], columns[current])):
            kept.append(current)
    return dense[:, kept]


def assert_same_matrix(result, expected):
    """Shape, values and NaN positions agree, and the result is a CSC matrix."""
    assert isinstance(result, sps.csc_matrix)
    assert result.dtype == np.float64
    dense = result.toarray()
    assert dense.shape == expected.shape
    np.testing.assert_array_equal(dense, expected)


def test_duplicate_columns_collapse_into_lexicographic_order():
    # Spinach's own test suite's duplicate-column matrix; its distinct columns are
    # [0 -1 3 0], [0 0 0 0] and [0 1 0 -2], and the second row decides
    # fmt: off
    matrix = sps.csc_matrix(np.array([[ 0,  0,  0, 0,  0,  0],
                                      [ 1,  1, -1, 0, -1,  1],
                                      [ 0,  0,  3, 0,  3,  0],
                                      [-2, -2,  0, 0,  0, -2]], dtype=np.float64))
    expected = np.array([[ 0, 0,  0],
                         [-1, 0,  1],
                         [ 3, 0,  0],
                         [ 0, 0, -2]], dtype=np.float64)
    # fmt: on
    assert_same_matrix(spunicols(matrix), expected)


def test_an_entry_below_zero_sorts_before_the_end_of_a_column_and_one_above_zero_after():
    # Columns [0 -1 0], [0 0 -1], [0 0 0], [0 0 1] and [0 1 0] in ascending
    # order, given in a shuffled order; the earliest difference decides
    # fmt: off
    matrix = sps.csc_matrix(np.array([[0,  0, 0,  0, 0],
                                      [1,  0, 0, -1, 0],
                                      [0, -1, 0,  0, 1]], dtype=np.float64))
    expected = np.array([[ 0,  0, 0, 0, 0],
                         [-1,  0, 0, 0, 1],
                         [ 0, -1, 0, 1, 0]], dtype=np.float64)
    # fmt: on
    assert_same_matrix(spunicols(matrix), expected)


def test_nan_columns_are_kept_and_sort_after_infinity():
    # Spinach's own test suite's nonfinite matrix: the two NaN columns are both kept,
    # behind every column that starts with a number, and -Inf precedes Inf
    # fmt: off
    matrix = sps.csc_matrix(np.array([[      0,       0, np.nan, np.nan,       0],
                                      [ np.inf,  np.inf,      0,      0, -np.inf],
                                      [-np.inf, -np.inf,      1,      1,       1],
                                      [      0,       0,      2,      2,       0]], dtype=np.float64))
    expected = np.array([[      0,       0, np.nan, np.nan],
                         [-np.inf,  np.inf,      0,      0],
                         [      1, -np.inf,      1,      1],
                         [      0,       0,      2,      2]], dtype=np.float64)
    # fmt: on
    result = spunicols(matrix)
    assert isinstance(result, sps.csc_matrix)
    np.testing.assert_array_equal(result.toarray(), expected)


@pytest.mark.parametrize(
    'shape, expected_shape',
    [((0, 0), (0, 0)), ((0, 5), (0, 1)), ((4, 0), (4, 0)), ((4, 3), (4, 1))],
)
def test_the_empty_and_all_zero_shapes_follow_unique_rows(shape, expected_shape):
    # A row-less matrix collapses to one column and a column-less one keeps
    # its rows, as MATLAB's unique(A.','rows').' returns them
    result = spunicols(sps.csc_matrix(shape, dtype=np.float64))
    assert isinstance(result, sps.csc_matrix)
    assert result.shape == expected_shape
    assert result.nnz == 0


def test_a_matrix_too_large_to_densify_keeps_its_unique_columns():
    # 2**60 rows: the dense form would need 2**64 bytes per column
    n_rows = 2**60
    rows = np.array([5, n_rows - 1, 5, 7], dtype=np.int64)
    cols = np.array([0, 1, 2, 3], dtype=np.int64)
    vals = np.array([1.0, 2.0, 1.0, -1.0])
    matrix = sps.csc_matrix((vals, (rows, cols)), shape=(n_rows, 4))
    result = spunicols(matrix)

    # Column 2 repeats column 0; [.. -1 at row 7 ..] sorts first, and the
    # column whose only entry is at the last row precedes the one at row 5,
    # since it is zero where the other is 1
    assert isinstance(result, sps.csc_matrix)
    assert result.shape == (n_rows, 3)
    np.testing.assert_array_equal(result.indptr, [0, 1, 2, 3])
    np.testing.assert_array_equal(result.indices, [7, n_rows - 1, 5])
    np.testing.assert_array_equal(result.data, [-1.0, 2.0, 1.0])


def test_stored_zeros_and_duplicate_entries_are_values_not_structure():
    # Column 0 stores an explicit zero and a negative zero beside its 1, and
    # column 1 stores the 1 as 0.5 + 0.5, so the two are the same column
    rows = np.array([0, 1, 2, 1, 1], dtype=np.int64)
    cols = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    vals = np.array([0.0, 1.0, -0.0, 0.5, 0.5])
    matrix = sps.coo_matrix((vals, (rows, cols)), shape=(3, 2))
    before = (matrix.row.copy(), matrix.col.copy(), matrix.data.copy())
    result = spunicols(matrix)
    assert_same_matrix(result, np.array([[0.0], [1.0], [0.0]]))
    assert result.nnz == 1

    # The caller's matrix is not canonicalised in place
    np.testing.assert_array_equal(matrix.row, before[0])
    np.testing.assert_array_equal(matrix.col, before[1])
    np.testing.assert_array_equal(matrix.data, before[2])


def test_random_sparse_matrices_match_the_definition():
    # Small integer values make ties, duplicate columns and shared prefixes
    # common; a few NaN and Inf entries are planted on top
    rng = np.random.default_rng(20261027)
    for trial in range(300):
        n_rows = int(rng.integers(0, 9))
        n_cols = int(rng.integers(0, 25))
        dense = rng.integers(-2, 3, size=(n_rows, n_cols)).astype(np.float64)
        dense[rng.random((n_rows, n_cols)) < 0.5] = 0.0
        if n_cols > 3:
            dense[:, rng.integers(0, n_cols, size=n_cols // 3)] = dense[:, rng.integers(0, n_cols, size=n_cols // 3)]
        if (n_rows > 0) and (n_cols > 0) and (trial % 4 == 0):
            dense[rng.integers(0, n_rows), rng.integers(0, n_cols)] = np.nan
        if (n_rows > 0) and (n_cols > 0) and (trial % 5 == 0):
            dense[rng.integers(0, n_rows), rng.integers(0, n_cols)] = rng.choice([-np.inf, np.inf])
        matrix = sps.csc_matrix(dense)
        result = spunicols(matrix)
        assert isinstance(result, sps.csc_matrix)
        np.testing.assert_array_equal(result.toarray(), reference_unique_columns(matrix))


def test_other_sparse_formats_are_accepted_and_csc_is_returned():
    # fmt: off
    dense = np.array([[1, 0, 1],
                      [0, 2, 0]], dtype=np.float64)
    # fmt: on
    expected = np.array([[0, 1], [2, 0]], dtype=np.float64)
    for matrix in (sps.csr_matrix(dense), sps.coo_matrix(dense), sps.csc_array(dense), sps.lil_matrix(dense)):
        assert_same_matrix(spunicols(matrix), expected)


@pytest.mark.parametrize(
    'argument',
    [
        np.eye(3),
        sps.csc_matrix(np.eye(3), dtype=np.complex128),
        sps.csc_matrix(np.eye(3), dtype=np.float32),
        sps.csc_matrix(np.eye(3), dtype=np.int64),
        sps.csc_matrix(np.eye(3), dtype=bool),
        sps.coo_array(np.array([1.0, 0.0, 2.0])),
        [[1.0, 0.0], [0.0, 1.0]],
    ],
    ids=['dense', 'complex', 'float32', 'int64', 'logical', 'one-dimensional', 'list'],
)
def test_anything_but_a_sparse_real_double_matrix_is_refused(argument):
    with pytest.raises(ValueError, match=r'^A must be a sparse real double matrix\.$'):
        spunicols(argument)


def ten_row_matrix():
    """A 1 at row 5, a 2 at the last row, the 1 again and a -1 at row 7, one per column of ten rows."""
    matrix = np.zeros((10, 4))
    matrix[5, 0] = 1.0
    matrix[9, 1] = 2.0
    matrix[5, 2] = 1.0
    matrix[7, 3] = -1.0
    return matrix


def ten_row_unique_columns():
    """MATLAB's unique columns of ten_row_matrix(): the -1 at row 7, the 2 at row 9, the 1 at row 5."""
    matrix = np.zeros((10, 3))
    matrix[7, 0] = -1.0
    matrix[9, 1] = 2.0
    matrix[5, 2] = 1.0
    return matrix


# Each input with the unique(A.','rows').' that MATLAB R2025b returned for it
# fmt: off
MATLAB_UNIQUE_COLUMNS = {
    'duplicates': (np.array([[ 0,  0,  0, 0,  0,  0],
                             [ 1,  1, -1, 0, -1,  1],
                             [ 0,  0,  3, 0,  3,  0],
                             [-2, -2,  0, 0,  0, -2]], dtype=np.float64),
                   np.array([[ 0, 0,  0],
                             [-1, 0,  1],
                             [ 3, 0,  0],
                             [ 0, 0, -2]], dtype=np.float64)),
    'signs': (np.array([[0,  0, 0,  0, 0],
                        [1,  0, 0, -1, 0],
                        [0, -1, 0,  0, 1]], dtype=np.float64),
              np.array([[ 0,  0, 0, 0, 0],
                        [-1,  0, 0, 0, 1],
                        [ 0, -1, 0, 1, 0]], dtype=np.float64)),
    'same signs in other rows': (np.array([[1, 0, 0, -1,  0,  0, 0,  1, 1, -1, -1],
                                           [0, 1, 2,  0, -1, -2, 0, -1, 1,  1, -1]], dtype=np.float64),
                                 np.array([[-1, -1, -1,  0,  0, 0, 0, 0,  1, 1, 1],
                                           [-1,  0,  1, -2, -1, 0, 1, 2, -1, 0, 1]], dtype=np.float64)),
    'nonfinite': (np.array([[      0,       0, np.nan, np.nan,       0],
                            [ np.inf,  np.inf,      0,      0, -np.inf],
                            [-np.inf, -np.inf,      1,      1,       1],
                            [      0,       0,      2,      2,       0]], dtype=np.float64),
                  np.array([[      0,       0, np.nan, np.nan],
                            [-np.inf,  np.inf,      0,      0],
                            [      1, -np.inf,      1,      1],
                            [      0,       0,      2,      2]], dtype=np.float64)),
    'nan ties': (np.array([[np.nan, np.nan, np.nan, 0],
                           [     1,      0,      1, 1]], dtype=np.float64),
                 np.array([[0, np.nan, np.nan, np.nan],
                           [1,      0,      1,      1]], dtype=np.float64)),
    'ten rows': (ten_row_matrix(), ten_row_unique_columns()),
    'empty': (np.zeros((0, 0)), np.zeros((0, 0))),
    'no rows': (np.zeros((0, 5)), np.zeros((0, 1))),
    'no columns': (np.zeros((4, 0)), np.zeros((4, 0))),
    'all zero': (np.zeros((4, 3)), np.zeros((4, 1))),
}
# fmt: on


@pytest.mark.parametrize('case', list(MATLAB_UNIQUE_COLUMNS))
def test_the_unique_columns_are_the_ones_matlab_returns(case):
    # Shape, values, NaN positions and the stored entries all agree, and
    # MATLAB never stores a zero, NaN counting as non-zero
    matrix, expected = MATLAB_UNIQUE_COLUMNS[case]
    result = spunicols(sps.csc_matrix(matrix))
    assert isinstance(result, sps.csc_matrix)
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result.toarray(), expected)
    assert result.nnz == np.count_nonzero(expected)
