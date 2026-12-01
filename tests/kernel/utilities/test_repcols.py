"""Tests for kernel/utilities/repcols.py.

The reference answers are repcols.m's own, printed by MATLAB R2025b. Its columns
are 1-based there and 0-based here. The cell array cases carry the point: the
elements of a cell array are returned as they are, and numpy must not get to read
equal-shape elements as extra dimensions of one array.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import repcols, reprows


def test_replicating_columns_is_replicating_the_rows_of_the_transpose():
    """B=A(:,col_idx) and B.'=A.'(col_idx,:): an identity that holds whatever the element is, element by element."""
    first, second, third, fourth = np.eye(2), 2 * np.eye(2), 3 * np.eye(2), 4 * np.eye(2)
    cell_array = [[first, second], [third, fourth]]
    transposed = [[first, third], [second, fourth]]
    by_columns = repcols(cell_array, [1], [3])
    by_rows = reprows(transposed, [1], [3])
    assert len(by_columns) == 2 and all(len(row) == 4 for row in by_columns) and len(by_rows) == 4
    for row_index in range(2):
        for column_index in range(4):
            assert by_columns[row_index][column_index] is by_rows[column_index][row_index]
    assert by_columns[0][3] is second and by_columns[1][1] is fourth


def test_a_cell_array_of_unequal_elements_keeps_them():
    """repcols({eye(2),eye(3);1,'a'},2,2) printed a 2x3 cell of eye(3), eye(3) and 'a', by MATLAB R2025b."""
    identity_2, identity_3 = np.eye(2), np.eye(3)
    answer = repcols([[identity_2, identity_3], [1, 'a']], [1], [2])
    assert answer[0][0] is identity_2 and answer[0][1] is identity_3 and answer[0][2] is identity_3
    assert answer[1] == [1, 'a', 'a']


def test_a_matrix_replicates_its_column_in_place():
    """The numeric branch, A(:,col_idx)."""
    matrix = np.array([[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(repcols(matrix, [1], [3]), [[1, 2, 2, 2, 3], [4, 5, 5, 5, 6]])


def test_several_columns_take_their_own_counts():
    """rep_counts pairs with col_nums, whatever their order."""
    matrix = np.array([[1, 2, 3]])
    np.testing.assert_array_equal(repcols(matrix, [2, 0], [2, 3]), [[1, 1, 1, 2, 3, 3]])


def test_equal_shape_elements_of_a_cell_row_stay_arrays():
    """repcols({eye(2) 2*eye(2)},1,2) is {eye(2), eye(2), 2*eye(2)}, each a double matrix."""
    first, second = np.eye(2), 2 * np.eye(2)
    answer = repcols([[first, second]], [0], [2])
    assert len(answer) == 1
    assert [id(element) for element in answer[0]] == [id(first), id(first), id(second)]


def test_unequal_shape_elements_of_a_cell_row_are_replicated():
    """repcols({eye(2) eye(3)},2,2) is 1x3: the elements need not share a shape."""
    first, second = np.eye(2), np.eye(3)
    answer = repcols([[first, second]], [1], [2])
    assert [id(element) for element in answer[0]] == [id(first), id(second), id(second)]


def test_a_list_of_lists_is_replicated_row_by_row():
    """A 2x2 cell array, numbers in it, comes back as a list of lists of numbers."""
    assert repcols([[1, 2], [3, 4]], [1], [2]) == [[1, 2, 2], [3, 4, 4]]


def test_a_flat_list_is_a_single_row():
    """A 1xN cell array in its plainest Python spelling, a flat list."""
    assert repcols(['a', 'b', 'c'], [0], [2]) == ['a', 'a', 'b', 'c']


def test_a_1d_array_is_a_single_row():
    """repcols([1 2 3],1,2) is [1 1 2 3]."""
    answer = repcols(np.array([1, 2, 3]), 0, 2)
    assert answer.shape == (4,)
    np.testing.assert_array_equal(answer, [1, 1, 2, 3])


def test_a_zero_dimensional_array_is_a_one_element_row():
    """repcols(5,1,2) is [5 5]."""
    np.testing.assert_array_equal(repcols(np.array(5.0), 0, 2), [5.0, 5.0])


@pytest.mark.parametrize(
    'A',
    [np.array([1, 2, 3]), ['a', 'b', 'c'], [[1, 2, 3]], np.array([[1, 2, 3]])],
    ids=['1d-array', 'flat-list', 'list-of-lists', 'matrix'],
)
def test_a_column_past_the_end_is_refused(A):
    """repcols([1 2 3],4,2) errors in the .m's grumble in every spelling."""
    with pytest.raises(ValueError, match='col_nums indices exceed matrix dimension'):
        repcols(A, [3], [2])


def test_a_ragged_list_of_lists_is_refused():
    """A cell array is rectangular."""
    with pytest.raises(ValueError, match='rows of one length'):
        repcols([[1, 2], [3]], [0], [2])


def test_the_input_is_left_alone():
    """The caller's list keeps its length."""
    cell_row = [[1, 2]]
    repcols(cell_row, [0], [3])
    assert cell_row == [[1, 2]]


def test_the_grumble_checks_the_indices_and_the_counts():
    """The other refusals of the .m's grumble."""
    with pytest.raises(ValueError, match='A must be numeric or a list'):
        repcols('abc', [0], [2])
    with pytest.raises(ValueError, match='col_nums must be a vector'):
        repcols(np.eye(2), [-1], [2])
    with pytest.raises(ValueError, match='rep_counts must match'):
        repcols(np.eye(2), [0], [0])
    with pytest.raises(ValueError, match='must not contain duplicates'):
        repcols(np.eye(2), [0, 0], [2, 2])
