"""Tests for kernel/utilities/reprows.py.

The reference answers are reprows.m's own, printed by MATLAB R2025b. Its rows are
1-based there and 0-based here. The cell array cases carry the point: the
elements of a cell array are returned as they are, and numpy must not get to read
equal-shape elements as extra dimensions of one array.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import reprows


def test_a_matrix_replicates_its_row_in_place():
    """The numeric branch, A(row_idx,:)."""
    matrix = np.array([[1, 2], [3, 4], [5, 6]])
    np.testing.assert_array_equal(reprows(matrix, [1], [2]), [[1, 2], [3, 4], [3, 4], [5, 6]])


def test_several_rows_take_their_own_counts():
    """rep_counts pairs with row_nums, whatever their order."""
    matrix = np.array([[1], [2], [3]])
    np.testing.assert_array_equal(reprows(matrix, [2, 0], [2, 3]), [[1], [1], [1], [2], [3], [3]])


def test_equal_shape_elements_of_a_cell_column_stay_arrays():
    """reprows({eye(2);2*eye(2)},1,2) is {eye(2);eye(2);2*eye(2)}, each a double matrix."""
    first, second = np.eye(2), 2 * np.eye(2)
    answer = reprows([[first], [second]], [0], [2])
    assert [id(row[0]) for row in answer] == [id(first), id(first), id(second)]


def test_unequal_shape_elements_of_a_cell_column_are_replicated():
    """The elements need not share a shape."""
    first, second = np.eye(2), np.eye(3)
    answer = reprows([[first], [second]], [1], [2])
    assert [id(row[0]) for row in answer] == [id(first), id(second), id(second)]


def test_a_list_of_lists_is_replicated_row_by_row():
    """A 2x2 cell array, numbers in it, comes back as a list of lists of numbers."""
    assert reprows([[1, 2], [3, 4]], [1], [2]) == [[1, 2], [3, 4], [3, 4]]


def test_replicated_rows_are_rows_of_their_own():
    """The replicas of a row are not one list, as the rows of a MATLAB cell array are not."""
    source_row = [1, 2]
    answer = reprows([source_row], [0], [2])
    assert answer[0] is not answer[1]
    assert answer[0] is not source_row


def test_a_flat_list_is_a_single_column():
    """reprows({'a';'b';'c'},1,2) is {'a';'a';'b';'c'}."""
    assert reprows(['a', 'b', 'c'], 0, 2) == ['a', 'a', 'b', 'c']


def test_a_1d_array_is_a_single_column():
    """reprows([1;2;3],1,2) is [1;1;2;3]."""
    answer = reprows(np.array([1, 2, 3]), 0, 2)
    assert answer.shape == (4,)
    np.testing.assert_array_equal(answer, [1, 1, 2, 3])


def test_a_zero_dimensional_array_is_a_one_element_column():
    """A 1x1 array replicates like a column of one."""
    np.testing.assert_array_equal(reprows(np.array(5.0), 0, 2), [5.0, 5.0])


@pytest.mark.parametrize(
    'A',
    [np.array([1, 2, 3]), ['a', 'b', 'c'], [[1], [2], [3]], np.array([[1], [2], [3]])],
    ids=['1d-array', 'flat-list', 'list-of-lists', 'matrix'],
)
def test_a_row_past_the_end_is_refused(A):
    """reprows([1;2;3],4,2) errors in the .m's grumble in every spelling."""
    with pytest.raises(ValueError, match='row_nums indices exceed matrix dimension'):
        reprows(A, [3], [2])


def test_a_ragged_list_of_lists_is_refused():
    """A cell array is rectangular."""
    with pytest.raises(ValueError, match='rows of one length'):
        reprows([[1, 2], [3]], [0], [2])


def test_the_grumble_checks_the_indices_and_the_counts():
    """The other refusals of the .m's grumble."""
    with pytest.raises(ValueError, match='A must be numeric or a list'):
        reprows('abc', [0], [2])
    with pytest.raises(ValueError, match='row_nums must be a vector'):
        reprows(np.eye(2), [-1], [2])
    with pytest.raises(ValueError, match='rep_counts must match'):
        reprows(np.eye(2), [0], [0])
    with pytest.raises(ValueError, match='must not contain duplicates'):
        reprows(np.eye(2), [0, 0], [2, 2])
