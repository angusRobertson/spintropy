"""Tests for kernel/utilities/killcross.py: the zeroing, and which index arrays the reference's uniqueness test accepts.

The reference refuses an index array unless it equals its own ``unique()``, which is sorted, free of repeats and a row
if the input was a row and a column otherwise. The indices here are zero-based.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import killcross

REPEAT_MESSAGE = 'repeated elements not allowed in the index arrays.'


def test_the_requested_columns_and_rows_are_zeroed():
    """Identity: only the rows in the second list and the columns in the first list are zero afterwards."""

    matrix = np.arange(1.0, 17.0).reshape(4, 4)
    result = killcross(matrix, [1, 3], [0, 2])
    expected = matrix.copy()
    expected[[0, 2], :] = 0
    expected[:, [1, 3]] = 0
    assert np.array_equal(result, expected)
    assert np.array_equal(matrix, np.arange(1.0, 17.0).reshape(4, 4))


def test_a_sparse_matrix_is_zeroed_as_the_dense_one_is():
    """The sparse branch gives the dense answer."""

    matrix = np.arange(1.0, 17.0).reshape(4, 4)
    assert np.array_equal(killcross(sps.csc_matrix(matrix), [1], [3]).toarray(), killcross(matrix, [1], [3]))


@pytest.mark.parametrize(('columns', 'rows'), [([3, 1], [0]), ([1], [2, 0]), (np.array([2, 1, 0]), [0])])
def test_an_unsorted_index_array_is_refused(columns, rows):
    """The reference's unique() is sorted, so an unsorted array of distinct indices is not equal to it."""

    with pytest.raises(ValueError, match=REPEAT_MESSAGE):
        killcross(np.ones((4, 4)), columns, rows)


@pytest.mark.parametrize(('columns', 'rows'), [([1, 1], [0]), ([1], [2, 2])])
def test_a_repeated_index_is_still_refused(columns, rows):
    with pytest.raises(ValueError, match=REPEAT_MESSAGE):
        killcross(np.ones((4, 4)), columns, rows)


def test_a_two_dimensional_matrix_of_indices_is_refused():
    """unique() of a matrix is a column, so a matrix of indices is never equal to it."""

    with pytest.raises(ValueError, match=REPEAT_MESSAGE):
        killcross(np.ones((4, 4)), np.array([[0, 1], [2, 3]]), [0])


def test_a_row_and_a_column_of_distinct_sorted_indices_are_accepted_and_agree_with_the_vector():
    """A (1,N) row and an (N,1) column are vectors in the reference, and select what the flat vector selects."""

    matrix = np.arange(1.0, 17.0).reshape(4, 4)
    flat = killcross(matrix, [0, 2], [1, 3])
    assert np.array_equal(killcross(matrix, np.array([[0, 2]]), np.array([[1, 3]])), flat)
    assert np.array_equal(killcross(matrix, np.array([[0], [2]]), np.array([[1], [3]])), flat)
    assert np.array_equal(killcross(sps.csc_matrix(matrix), np.array([[0, 2]]), [1, 3]).toarray(), flat)


@pytest.mark.parametrize('side', ['columns', 'rows'])
def test_of_the_orderings_of_distinct_indices_only_the_sorted_one_is_accepted(side):
    """Identity: x equals unique(x) for exactly one of the orderings of a set of distinct indices."""

    matrix = np.arange(1.0, 26.0).reshape(5, 5)
    accepted = []
    for ordering in itertools.permutations([0, 2, 3]):
        arguments = (list(ordering), [1]) if side == 'columns' else ([1], list(ordering))
        try:
            killcross(matrix, *arguments)
        except ValueError as refusal:
            assert str(refusal) == REPEAT_MESSAGE
        else:
            accepted.append(ordering)
    assert accepted == [(0, 2, 3)]


@pytest.mark.parametrize(
    'empty',
    [
        pytest.param([], id='list'),
        pytest.param(np.zeros(0), id='flat'),
        pytest.param(np.zeros((0, 0)), id='zero-by-zero'),
    ],
)
def test_an_empty_index_array_is_refused_on_either_side(empty):
    """Measured in R2025b: killcross(ones(2),[],1) and killcross(ones(2),1,[]) raise this message."""

    with pytest.raises(ValueError) as refusal:
        killcross(np.ones((2, 2)), empty, 0)
    assert str(refusal.value) == REPEAT_MESSAGE
    with pytest.raises(ValueError) as refusal:
        killcross(np.ones((2, 2)), 0, empty)
    assert str(refusal.value) == REPEAT_MESSAGE


@pytest.mark.parametrize(
    'empty', [pytest.param(np.zeros((1, 0)), id='row'), pytest.param(np.zeros((0, 1)), id='column')]
)
def test_an_empty_row_or_column_selects_nothing(empty):
    """Measured in R2025b: zeros(1,0) and zeros(0,1) are accepted, and only the other index is zeroed."""

    assert killcross(np.ones((2, 2)), empty, 0).tolist() == [[0.0, 0.0], [1.0, 1.0]]
    assert killcross(np.ones((2, 2)), 0, empty).tolist() == [[0.0, 1.0], [0.0, 1.0]]


@pytest.mark.parametrize(
    'empty', [pytest.param(np.array([], dtype=int), id='integer-flat'), pytest.param((), id='tuple')]
)
def test_every_python_spelling_of_a_flat_empty_is_the_refused_zero_by_zero(empty):
    """[] is the only empty a MATLAB caller writes by hand: killcross(ones(2),[],1) is refused in R2025b."""

    with pytest.raises(ValueError) as refusal:
        killcross(np.ones((2, 2)), empty, 0)
    assert str(refusal.value) == REPEAT_MESSAGE


def test_an_empty_row_selects_nothing_in_a_sparse_matrix_too():
    """Measured in R2025b: killcross(sparse(ones(2)),zeros(1,0),1) is [0 0;1 1], and sparse."""

    answer = killcross(sps.csr_matrix(np.ones((2, 2))), np.zeros((1, 0)), 0)
    assert sps.issparse(answer)
    assert answer.toarray().tolist() == [[0.0, 0.0], [1.0, 1.0]]


def test_a_scalar_index_is_accepted():
    """Measured in R2025b: killcross(ones(2),2,1) zeroes row 1 and column 2, one-based."""

    assert killcross(np.ones((2, 2)), 1, 0).tolist() == [[0.0, 0.0], [1.0, 0.0]]
