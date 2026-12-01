"""Tests for kernel/overloads/cell/plus.py.

The reference answers are @cell/plus.m's own, printed by MATLAB R2025b. A{n}+B{n}
on a cell element dispatches back to @cell/plus there, whichever operand is the
cell. Python's list + list concatenates, and numpy's array + list broadcasts, so
plus() must dispatch back by hand.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.overloads.cell.plus import plus
from spintropy.kernel.overloads.struct.plus import plus as struct_plus

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[5.0, 6.0], [7.0, 8.0]])
C = np.array([[9.0, 10.0], [11.0, 12.0]])
D = np.array([[13.0, 14.0], [15.0, 16.0]])


def _assert_cells(answer, wanted):
    """The same nesting, and the same matrix at every leaf."""
    if isinstance(wanted, list):
        assert isinstance(answer, list) and len(answer) == len(wanted)
        for answer_element, wanted_element in zip(answer, wanted):
            _assert_cells(answer_element, wanted_element)
    else:
        np.testing.assert_array_equal(answer, wanted)


def test_flat_lists_add_cell_by_cell():
    """The case that always worked."""
    _assert_cells(plus([A, B], [C, D]), [A + C, B + D])


def test_a_flat_list_and_a_number_or_matrix_add_to_each_cell():
    """Both operand orders of the .m's second and third arms."""
    _assert_cells(plus([A, B], 2), [A + 2, B + 2])
    _assert_cells(plus(2, [A, B]), [A + 2, B + 2])
    _assert_cells(plus([A, B], C), [A + C, B + C])
    _assert_cells(plus(C, [A, B]), [A + C, B + C])


def test_nested_cells_add_element_by_element():
    """{{A,B}}+{{C,D}} is {{A+C,B+D}}, never [[A,B,C,D]]: [10 12;14 16] and [18 20;22 24]."""
    _assert_cells(
        plus([[A, B]], [[C, D]]),
        [[np.array([[10.0, 12.0], [14.0, 16.0]]), np.array([[18.0, 20.0], [22.0, 24.0]])]],
    )


def test_a_list_of_lists_adds_element_by_element():
    """{A B;C D}+{D C;B A}: all four sums are [14 16;18 20]."""
    wanted = np.array([[14.0, 16.0], [18.0, 20.0]])
    _assert_cells(plus([[A, B], [C, D]], [[D, C], [B, A]]), [[wanted, wanted], [wanted, wanted]])


def test_a_nested_cell_and_a_flat_cell_add_to_each_inner_cell():
    """{{A,B}}+{C}: the inner addition is a cell and a matrix, so the .m's second arm."""
    _assert_cells(plus([[A, B]], [C]), [[A + C, B + C]])


def test_a_nested_cell_and_a_matrix_add_to_each_inner_cell():
    """{{A,B}}+C and C+{{A,B}}, both orders, never numpy's broadcast of a list."""
    _assert_cells(plus([[A, B]], C), [[A + C, B + C]])
    _assert_cells(plus(C, [[A, B]]), [[A + C, B + C]])


def test_elements_of_different_extents_add_as_their_elements_do():
    """{1}+{eye(2)} is {[2 1;1 2]}: size compares the cells, and the elements then add as numbers."""
    _assert_cells(plus([1.0], [np.eye(2)]), [np.array([[2.0, 1.0], [1.0, 2.0]])])


def test_cells_of_differently_shaped_matrices_add_cell_by_cell():
    """Cells of one topology need not hold one shape, where numpy could not stack them."""
    _assert_cells(plus([np.eye(2), np.eye(3)], [np.eye(2), np.eye(3)]), [2 * np.eye(2), 2 * np.eye(3)])


def test_sparse_elements_stay_sparse():
    """A sparse leaf adds as sparse."""
    answer = plus([[sps.csr_matrix(A)]], [[sps.csr_matrix(B)]])
    assert sps.issparse(answer[0][0])
    np.testing.assert_array_equal(answer[0][0].toarray(), A + B)


@pytest.mark.parametrize(
    ('left', 'right', 'wanted'),
    [
        pytest.param([sps.csr_matrix(A)], [1], [[2.0, 3.0], [4.0, 5.0]], id='sparse-plus-one-in-a-cell'),
        pytest.param([1], [sps.csr_matrix(A)], [[2.0, 3.0], [4.0, 5.0]], id='one-plus-sparse-in-a-cell'),
        pytest.param([sps.csr_matrix(A)], [0], [[1.0, 2.0], [3.0, 4.0]], id='sparse-plus-zero'),
        pytest.param([0], [sps.csr_matrix(A)], [[1.0, 2.0], [3.0, 4.0]], id='zero-plus-sparse'),
        pytest.param([sps.csr_matrix(A)], 1, [[2.0, 3.0], [4.0, 5.0]], id='sparse-plus-one'),
        pytest.param(1, [sps.csr_matrix(A)], [[2.0, 3.0], [4.0, 5.0]], id='one-plus-sparse'),
        pytest.param([sps.csr_matrix(A)], [np.ones((1, 1))], [[2.0, 3.0], [4.0, 5.0]], id='one-by-one-dense'),
        pytest.param([sps.csr_matrix([[1.0]])], [A], [[2.0, 3.0], [4.0, 5.0]], id='one-by-one-sparse-plus-dense'),
        pytest.param([A], [sps.csr_matrix(A)], [[2.0, 4.0], [6.0, 8.0]], id='dense-plus-sparse'),
        pytest.param([sps.csr_matrix(A)], [A], [[2.0, 4.0], [6.0, 8.0]], id='sparse-plus-dense'),
    ],
)
def test_a_sparse_element_beside_a_dense_one_or_a_number_gives_a_full_array(left, right, wanted):
    """Each answer has issparse 0 in MATLAB R2025b. The exact type is read, as np.asarray would hide an np.matrix."""
    answer = plus(left, right)[0]
    assert type(answer) is np.ndarray
    assert answer.tolist() == wanted


@pytest.mark.parametrize(
    ('left', 'right'),
    [
        pytest.param([[sps.csr_matrix(A)]], [[1]], id='nested-sparse-plus-nested-one'),
        pytest.param([1], [[sps.csr_matrix(A)]], id='flat-one-plus-nested-sparse'),
    ],
)
def test_a_sparse_leaf_of_a_nested_cell_beside_a_number_is_full(left, right):
    """MATLAB R2025b: {{S}}+{{1}} and {1}+{{S}} are [2 3;4 5] with issparse 0."""
    answer = plus(left, right)[0][0]
    assert type(answer) is np.ndarray
    assert answer.tolist() == [[2.0, 3.0], [4.0, 5.0]]


def test_a_sparse_leaf_beside_a_column_expands_on_either_side():
    """MATLAB R2025b: {S}+{[1;2]} is [2 3;5 6] with issparse 0, and addition commutes."""
    column = np.array([[1.0], [2.0]])
    for answer in (plus([sps.csr_matrix(A)], [column])[0], plus([column], [sps.csr_matrix(A)])[0]):
        assert type(answer) is np.ndarray
        assert answer.tolist() == [[2.0, 3.0], [5.0, 6.0]]


def test_the_topology_is_checked_at_each_level():
    """{{A,B}}+{{C}} raises the .m's own message from the inner call, as [A,B]+[C] does from the outer."""
    with pytest.raises(ValueError, match='cell arrays must have the same topology'):
        plus([[A, B]], [[C]])
    with pytest.raises(ValueError, match='cell arrays must have the same topology'):
        plus([A, B], [C])


def test_a_non_numeric_operand_is_refused():
    """The grumble's first two checks."""
    with pytest.raises(ValueError, match='A must be either numeric'):
        plus('a', [A])
    with pytest.raises(ValueError, match='B must be either numeric'):
        plus([A], 'a')


def test_the_operands_are_not_written_through():
    """MATLAB's value semantics: both operands keep their structure."""
    left = [[A, B]]
    right = [[C, D]]
    plus(left, right)
    assert left[0][0] is A and left[0][1] is B and len(left[0]) == 2
    assert right[0][0] is C and right[0][1] is D and len(right[0]) == 2


def test_three_levels_of_nesting_add_at_the_leaves():
    """{{{A},B}}+{{{C},D}} printed [10 12;14 16] and [18 20;22 24] by MATLAB R2025b."""
    answer = plus([[[A], B]], [[[C], D]])
    np.testing.assert_array_equal(answer[0][0][0], np.array([[10.0, 12.0], [14.0, 16.0]]))
    np.testing.assert_array_equal(answer[0][1], np.array([[18.0, 20.0], [22.0, 24.0]]))


def test_a_nested_cell_beside_a_flat_cell_of_its_length():
    """{{A,B};{C,D}}+{A;B} printed {{A+A,B+A};{C+B,D+B}} by MATLAB R2025b: each flat element reaches its own row."""
    _assert_cells(plus([[A, B], [C, D]], [A, B]), [[A + A, B + A], [C + B, D + B]])


def test_a_structure_field_holding_a_nested_cell_adds_at_the_leaves():
    """The struct overload's route here: x={{A,B}} plus x={{C,D}} printed x={{A+C,B+D}} by MATLAB R2025b."""
    answer = struct_plus({'x': [[A, B]]}, {'x': [[C, D]]})
    _assert_cells(answer['x'], [[A + C, B + D]])
