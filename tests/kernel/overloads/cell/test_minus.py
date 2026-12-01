"""Tests for kernel/overloads/cell/minus.py.

@cell/minus.m checks the topology of two cells with ``isequal(size(A),size(B))``, which looks at the
grid of the cells and at nothing inside them. Comparing ``np.shape(a)`` with ``np.shape(b)`` instead
would run numpy over the whole list and so read the shapes of the elements into the answer.

The reference answers are @cell/minus.m's own, printed by MATLAB R2025b: ``minus({eye(2),eye(3)},
{eye(2),eye(3)})`` is ``{zeros(2),zeros(3)}``, ``{A,B}-{sparse(C),sparse(C)}`` is the dense
``{A-C,B-C}``, ``{A,B}-{1.0,2.0}`` is ``{A-1,B-2}``, ``{1}-{eye(2)}`` is ``[0 1;1 0]``, and a cell
of sparse matrices minus a cell of sparse matrices stays sparse.

A{n}-B{n} on a cell element dispatches back to @cell/minus there, whichever operand is the cell, and a
sparse matrix beside a number or a full matrix gives a full answer. The answers in the last two groups
of tests are MATLAB R2025b's too.

Coverage: the topology check, the three arms of the dispatch, nested cells and sparse leaves.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.overloads.cell.minus import minus

A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[5.0, 6.0], [7.0, 8.0]])
C = np.array([[9.0, 10.0], [11.0, 12.0]])


def test_cells_of_differently_shaped_matrices_subtract_cell_by_cell():
    """Cells of one topology need not hold one shape, where numpy could not stack them."""
    answer = minus([np.eye(2), np.eye(3)], [np.eye(2), np.eye(3)])
    np.testing.assert_array_equal(answer[0], np.zeros((2, 2)))
    np.testing.assert_array_equal(answer[1], np.zeros((3, 3)))


def test_a_dense_cell_minus_a_sparse_cell_is_the_dense_difference():
    """{A,B}-{sparse(C),sparse(C)} is the dense {[-8 -8;-8 -8],[-4 -4;-4 -4]} in MATLAB."""
    answer = minus([A, B], [sps.csr_matrix(C), sps.csr_matrix(C)])
    np.testing.assert_array_equal(np.asarray(answer[0]), A - C)
    np.testing.assert_array_equal(np.asarray(answer[1]), B - C)


def test_a_cell_minus_a_cell_of_scalars_subtracts_the_scalar_from_its_own_matrix():
    """{A,B}-{1.0,2.0} is {A-1,B-2}: [0 1;2 3] and [3 4;5 6]."""
    answer = minus([A, B], [1.0, 2.0])
    np.testing.assert_array_equal(answer[0], A - 1.0)
    np.testing.assert_array_equal(answer[1], B - 2.0)


def test_elements_of_different_extents_subtract_as_their_elements_do():
    """{1}-{eye(2)} is [0 1;1 0]: size compares the cells, and the elements then subtract as numbers."""
    answer = minus([1.0], [np.eye(2)])
    np.testing.assert_array_equal(answer[0], np.array([[0.0, 1.0], [1.0, 0.0]]))


def test_sparse_elements_stay_sparse():
    """A cell of sparse matrices minus a cell of sparse matrices is a cell of sparse matrices."""
    answer = minus([sps.csr_matrix(A), sps.csr_matrix(B)], [sps.csr_matrix(C), sps.csr_matrix(C)])
    assert sps.issparse(answer[0]) and sps.issparse(answer[1])
    np.testing.assert_array_equal(answer[0].toarray(), A - C)


def test_a_cell_and_a_number_or_matrix_subtract_from_each_cell():
    """Both operand orders of the .m's second and third arms."""
    np.testing.assert_array_equal(minus([A, B], 2)[1], B - 2)
    np.testing.assert_array_equal(minus(2, [A, B])[1], 2 - B)
    np.testing.assert_array_equal(minus([A, B], C)[0], A - C)
    np.testing.assert_array_equal(minus(C, [A, B])[0], C - A)


@pytest.mark.parametrize(
    'minuend, subtrahend',
    [
        pytest.param([np.eye(2), 3 * np.eye(3)], [A, np.ones((3, 3))], id='mixed-shapes'),
        pytest.param([A, B], [sps.csr_matrix(C), sps.csr_matrix(A)], id='dense-and-sparse'),
        pytest.param([A, B], [1.0, 2.5], id='matrices-and-scalars'),
    ],
)
def test_adding_back_what_was_subtracted_returns_each_cell(minuend, subtrahend):
    """(A-B)+B is A cell by cell, whatever the elements of the two cells are."""
    returned = [difference + subtrahend[n] for n, difference in enumerate(minus(minuend, subtrahend))]
    assert len(returned) == len(minuend)
    for got, original in zip(returned, minuend):
        np.testing.assert_allclose(np.asarray(got), original, rtol=0, atol=1e-14)


S = sps.csr_matrix(A)
EIGHTS = np.array([[-8.0, -8.0], [-8.0, -8.0]])
FOURS = np.array([[-4.0, -4.0], [-4.0, -4.0]])


def _assert_nested(answer, first, second):
    """A cell holding one cell of two matrices, each an ndarray of the given values."""
    assert isinstance(answer, list) and len(answer) == 1
    assert isinstance(answer[0], list) and len(answer[0]) == 2
    np.testing.assert_array_equal(answer[0][0], first)
    np.testing.assert_array_equal(answer[0][1], second)


@pytest.mark.parametrize(
    'subtrahend', [pytest.param([[C, C]], id='nested'), pytest.param([C], id='flat'), pytest.param(C, id='matrix')]
)
def test_a_nested_cell_minus_anything_subtracts_at_the_leaves(subtrahend):
    """{{A,B}}-{{C,C}}, {{A,B}}-{C} and {{A,B}}-C are all {{[-8 -8;-8 -8],[-4 -4;-4 -4]}}, never numpy's broadcast."""
    _assert_nested(minus([[A, B]], subtrahend), EIGHTS, FOURS)


@pytest.mark.parametrize('minuend', [pytest.param([C], id='flat'), pytest.param(C, id='matrix')])
def test_anything_minus_a_nested_cell_subtracts_at_the_leaves(minuend):
    """C-{{A,B}} and {C}-{{A,B}} are both {{[8 8;8 8],[4 4;4 4]}}."""
    _assert_nested(minus(minuend, [[A, B]]), -EIGHTS, -FOURS)


def test_a_nested_mismatch_gets_the_topology_message():
    """{{A,B}}-{{C}} raises the .m's own message from the inner call."""
    with pytest.raises(ValueError) as refusal:
        minus([[A, B]], [[C]])
    assert str(refusal.value) == 'cell arrays must have the same topology.'


@pytest.mark.parametrize(
    ('minuend', 'subtrahend', 'wanted'),
    [
        pytest.param([S], [1], [[0.0, 1.0], [2.0, 3.0]], id='sparse-minus-one-in-a-cell'),
        pytest.param([1], [S], [[0.0, -1.0], [-2.0, -3.0]], id='one-minus-sparse-in-a-cell'),
        pytest.param([S], [0], [[1.0, 2.0], [3.0, 4.0]], id='sparse-minus-zero'),
        pytest.param([0], [S], [[-1.0, -2.0], [-3.0, -4.0]], id='zero-minus-sparse'),
        pytest.param([S], 1, [[0.0, 1.0], [2.0, 3.0]], id='sparse-minus-one'),
        pytest.param(1, [S], [[0.0, -1.0], [-2.0, -3.0]], id='one-minus-sparse'),
        pytest.param([S], [np.float64(1.0)], [[0.0, 1.0], [2.0, 3.0]], id='numpy-scalar'),
        pytest.param([S], [np.ones((1, 1))], [[0.0, 1.0], [2.0, 3.0]], id='one-by-one-dense'),
        pytest.param([sps.csr_matrix([[1.0]])], [A], [[0.0, -1.0], [-2.0, -3.0]], id='one-by-one-sparse-minus-dense'),
        pytest.param([A], [S], [[0.0, 0.0], [0.0, 0.0]], id='dense-minus-sparse'),
        pytest.param([S], [A], [[0.0, 0.0], [0.0, 0.0]], id='sparse-minus-dense'),
    ],
)
def test_a_sparse_element_beside_a_dense_one_or_a_number_gives_a_full_array(minuend, subtrahend, wanted):
    """Each answer has issparse 0 in MATLAB R2025b. The exact type is read, as np.asarray would hide an np.matrix."""
    answer = minus(minuend, subtrahend)[0]
    assert type(answer) is np.ndarray
    assert answer.tolist() == wanted


@pytest.mark.parametrize(
    ('minuend', 'subtrahend', 'wanted'),
    [
        pytest.param([[S]], [[1]], [[0.0, 1.0], [2.0, 3.0]], id='nested-sparse-minus-nested-one'),
        pytest.param([[S]], [1], [[0.0, 1.0], [2.0, 3.0]], id='nested-sparse-minus-flat-one'),
        pytest.param(1, [[S]], [[0.0, -1.0], [-2.0, -3.0]], id='one-minus-nested-sparse'),
    ],
)
def test_a_sparse_leaf_of_a_nested_cell_beside_a_number_is_full(minuend, subtrahend, wanted):
    """MATLAB R2025b: the rule for a sparse leaf holds at every depth, with issparse 0."""
    answer = minus(minuend, subtrahend)[0][0]
    assert type(answer) is np.ndarray
    assert answer.tolist() == wanted


@pytest.mark.parametrize('subtrahend', [pytest.param([[S]], id='nested'), pytest.param(S, id='bare')])
def test_a_sparse_leaf_minus_a_sparse_matrix_stays_sparse(subtrahend):
    """MATLAB R2025b: {{S}}-{{S}} and {{S}}-S have issparse 1 and are all zero."""
    answer = minus([[S]], subtrahend)[0][0]
    assert sps.issparse(answer)
    assert answer.toarray().tolist() == [[0.0, 0.0], [0.0, 0.0]]


def test_a_sparse_leaf_beside_a_row_expands_as_a_full_matrix_does():
    """MATLAB R2025b: {S}-{[1 2]} is [0 0;2 2] and {[1 2]}-{S} is [0 0;-2 -2], both with issparse 0."""
    row = np.array([[1.0, 2.0]])
    first = minus([S], [row])[0]
    second = minus([row], [S])[0]
    assert type(first) is np.ndarray and type(second) is np.ndarray
    assert first.tolist() == [[0.0, 0.0], [2.0, 2.0]]
    assert second.tolist() == [[0.0, 0.0], [-2.0, -2.0]]


def test_cells_of_different_lengths_are_refused():
    """The topology check still fires on the grid."""
    with pytest.raises(ValueError, match='cell arrays must have the same topology'):
        minus([A, B], [C])


def test_a_non_numeric_operand_is_refused():
    """The grumble's first two checks."""
    with pytest.raises(ValueError, match='A must be either numeric'):
        minus('a', [A])
    with pytest.raises(ValueError, match='B must be either numeric'):
        minus([A], 'a')
