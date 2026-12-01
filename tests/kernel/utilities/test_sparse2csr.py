"""Contract of `sparse2csr`: the 1-based CSR index arrays of the true entries of a logical matrix.

The `.m` builds both arrays from `nnz` and `find`, so it never sees a false entry and lists each row's columns in
ascending order. scipy's storage arrays promise neither. The values asserted below are what `sparse2csr.m` returned
on R2025b for the same logical content.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import sparse2csr


def _with_stored_false() -> sps.csc_matrix:
    """Logically [0 1 0;0 0 1;0 0 0], with one more stored entry, a False at (1,0)."""

    return sps.csc_matrix(([1.0, 0.0, 2.0], ([0, 1, 1], [1, 0, 2])), shape=(3, 3)).astype(bool)


def _with_unsorted_columns() -> sps.csr_matrix:
    """Logically [1 0 1;0 0 0;0 0 0], stored with its first row's columns in the order 2, 0."""

    return sps.csr_matrix((np.array([True, True]), np.array([2, 0]), np.array([0, 2, 2, 2])), shape=(3, 3))


def test_the_fixtures_are_what_they_claim():
    """Mutation guard: a fixture scipy had already tidied would prove nothing."""

    assert _with_stored_false().nnz == 3
    np.testing.assert_array_equal(_with_unsorted_columns().indices, [2, 0])


def test_a_stored_false_is_not_counted():
    """MATLAB returned row_ptr [1;2;3;3] and col_idx [2;3]."""

    row_ptr, col_idx = sparse2csr(_with_stored_false())

    np.testing.assert_array_equal(row_ptr, [1, 2, 3, 3])
    np.testing.assert_array_equal(col_idx, [2, 3])


def test_the_columns_of_a_row_ascend():
    """MATLAB returned row_ptr [1;3;3;3] and col_idx [1;3]."""

    row_ptr, col_idx = sparse2csr(_with_unsorted_columns())

    np.testing.assert_array_equal(row_ptr, [1, 3, 3, 3])
    np.testing.assert_array_equal(col_idx, [1, 3])


def test_the_input_is_not_changed():
    """Both clean-ups run on a copy, whatever format the caller's matrix is in."""

    unsorted_matrix = _with_unsorted_columns()
    stored_false_matrix = sps.csr_matrix(_with_stored_false())

    sparse2csr(unsorted_matrix)
    sparse2csr(stored_false_matrix)

    np.testing.assert_array_equal(unsorted_matrix.indices, [2, 0])
    assert stored_false_matrix.nnz == 3


@pytest.mark.parametrize('seed', [1, 2, 3])
def test_the_arrays_spell_the_true_entries_in_ascending_columns(seed):
    """Identity: the arrays rebuild the pattern of the true entries, from a stored form holding False and disorder."""

    rng = np.random.default_rng(seed)
    true_entries = rng.random((12, 12)) < 0.3
    stored_false = (rng.random((12, 12)) < 0.2) & ~true_entries
    rows, cols = np.nonzero(true_entries | stored_false)
    matrix = sps.csr_matrix((true_entries[rows, cols], (rows, cols)), shape=(12, 12))

    # Store each row's columns in descending order
    for row in range(12):
        span = slice(matrix.indptr[row], matrix.indptr[row + 1])
        matrix.indices[span] = matrix.indices[span][::-1]
        matrix.data[span] = matrix.data[span][::-1]
    matrix.has_sorted_indices = False
    assert matrix.nnz > np.count_nonzero(true_entries)

    row_ptr, col_idx = sparse2csr(matrix)

    rebuilt = np.zeros((12, 12), dtype=bool)
    for row in range(12):
        columns = col_idx[row_ptr[row] - 1 : row_ptr[row + 1] - 1] - 1
        assert np.all(np.diff(columns) > 0)
        rebuilt[row, columns] = True
    np.testing.assert_array_equal(rebuilt, true_entries)


@pytest.mark.parametrize(
    'argument',
    [np.eye(2, dtype=bool), sps.eye(2, format='csr')],
    ids=['dense', 'not-logical'],
)
def test_what_the_grumble_refuses(argument):
    with pytest.raises(ValueError, match='A must be a sparse logical matrix.'):
        sparse2csr(argument)
