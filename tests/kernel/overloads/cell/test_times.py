"""Tests for kernel/overloads/cell/times.py.

Target: src/spintropy/kernel/overloads/cell/times.py

`times.m` scales every cell by a scalar multiplier, and compares sizes only for a
multiplier that is not one. A body that compared the sizes for every operand,
with no scalar branch in its loops, would raise on a scalar beside two or more
cells, and on a 1x1 sparse multiplier beside any list.

MATLAB R2025b:

    {eye(2),2*eye(2)}.*3          ->  {3*eye(2), 6*eye(2)}, both full
    3.*{eye(2),2*eye(2)}          ->  {3*eye(2), 6*eye(2)}, both full
    {eye(2),2*eye(2)}.*sparse(3)  ->  {3*eye(2), 6*eye(2)}, both sparse
    sparse(3).*{eye(2),2*eye(2)}  ->  {3*eye(2), 6*eye(2)}, both sparse
    {}.*3                         ->  {}
    {eye(2),2*eye(2)}.*[2 3]      ->  {2*eye(2), 6*eye(2)}
    {eye(2),2*eye(2)}.*[2 3 4]    ->  error 'the array of scalars and the cell array must have the same dimensions.'
    {eye(2)}.*{eye(2)}            ->  error 'both arguments cannot be cell arrays.'
    {eye(2),2*eye(2)}.*true       ->  error 'B must be either numeric or a cell array.'
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.overloads.cell.times import times

EYE2 = np.eye(2)
SCALAR_SPELLINGS = [3.0, 3, np.float64(3.0), np.array(3.0), np.array([3.0]), np.array([[3.0]])]


@pytest.mark.parametrize('scalar', SCALAR_SPELLINGS)
def test_a_scalar_on_the_right_scales_every_cell(scalar):
    """`{eye(2),2*eye(2)}.*3`, as MATLAB returned it, for each spelling of the scalar."""
    product = times([EYE2, 2 * EYE2], scalar)

    assert len(product) == 2
    assert np.array_equal(product[0], 3 * EYE2)
    assert np.array_equal(product[1], 6 * EYE2)


@pytest.mark.parametrize('scalar', SCALAR_SPELLINGS)
def test_a_scalar_on_the_left_scales_every_cell(scalar):
    """`3.*{eye(2),2*eye(2)}`, as MATLAB returned it, for each spelling of the scalar."""
    product = times(scalar, [EYE2, 2 * EYE2])

    assert len(product) == 2
    assert np.array_equal(product[0], 3 * EYE2)
    assert np.array_equal(product[1], 6 * EYE2)


def test_a_1x1_sparse_scales_every_cell_to_a_sparse_matrix():
    """`{eye(2),2*eye(2)}.*sparse(3)` and the same on the left, as MATLAB returned them."""
    for product in (times([EYE2, 2 * EYE2], sps.csr_matrix([[3.0]])), times(sps.csr_matrix([[3.0]]), [EYE2, 2 * EYE2])):
        assert all(sps.issparse(element) for element in product)
        assert np.array_equal(product[0].toarray(), 3 * EYE2)
        assert np.array_equal(product[1].toarray(), 6 * EYE2)


def test_a_1x1_sparse_scales_a_list_of_one():
    """A list of one passes the size comparison, so this pins the scalar branch on a 1x1 sparse multiplier."""
    product = times([EYE2], sps.csr_matrix([[3.0]]))

    assert sps.issparse(product[0])
    assert np.array_equal(product[0].toarray(), 3 * EYE2)


def test_a_1x1_sparse_scales_a_number_in_the_cell_to_a_sparse_1x1():
    """`{sparse(2)}*3`, the same product in the other order, is a sparse 6 in MATLAB, so a number must not stay bare."""
    for product in (times([3.0], sps.csr_matrix([[2.0]])), times(sps.csr_matrix([[2.0]]), [3.0])):
        assert sps.issparse(product[0])
        assert product[0].shape == (1, 1)
        assert product[0].toarray().item() == 6.0


def test_a_scalar_scales_a_sparse_cell_to_a_sparse_matrix():
    """A sparse cell stays sparse, whichever side the scalar is on."""
    cell = [sps.csr_matrix(EYE2), sps.csr_matrix(2 * EYE2)]

    for product in (times(cell, 3.0), times(3.0, cell)):
        assert all(sps.issparse(element) for element in product)
        assert np.array_equal(product[1].toarray(), 6 * EYE2)


def test_a_scalar_scales_an_empty_list_to_an_empty_list():
    """`{}.*3`, as MATLAB returned it."""
    assert times([], 3.0) == []


def test_a_list_of_one_gives_what_it_gave_before_the_scalar_branch():
    """A one-element list is scaled element for element, with the scalar on either side or 1x1."""
    assert np.array_equal(times([EYE2], 3.0)[0], EYE2 * 3.0)
    assert np.array_equal(times(3.0, [EYE2])[0], 3.0 * EYE2)
    assert np.array_equal(times([EYE2], np.array([[3.0]]))[0], EYE2 * 3.0)


def test_the_cell_stays_on_the_side_it_was_on():
    """`A{n}*B` and `A*B{n}`: a Python complex times a NumPy float stays a Python complex, and the reverse does not."""
    assert type(times([2.0 + 1.0j], 2.0)[0]) is complex
    assert type(times(2.0, [2.0 + 1.0j])[0]) is np.complex128


def test_a_matching_array_multiplies_element_by_element():
    """`{eye(2),2*eye(2)}.*[2 3]`, as MATLAB returned it, in both orders."""
    for product in (times([EYE2, 2 * EYE2], np.array([2.0, 3.0])), times(np.array([2.0, 3.0]), [EYE2, 2 * EYE2])):
        assert np.array_equal(product[0], 2 * EYE2)
        assert np.array_equal(product[1], 6 * EYE2)


def test_an_array_of_the_wrong_size_is_still_refused():
    """The size comparison survives for a multiplier that is not a scalar."""
    with pytest.raises(ValueError, match='must have the same dimensions'):
        times([EYE2, 2 * EYE2], np.array([2.0, 3.0, 4.0]))
    with pytest.raises(ValueError, match='must have the same dimensions'):
        times(np.array([2.0, 3.0, 4.0]), [EYE2, 2 * EYE2])


def test_two_cell_arrays_are_refused_with_the_message_of_the_m_file():
    """`{eye(2)}.*{eye(2)}`, as MATLAB refused it, whether or not the lengths match."""
    with pytest.raises(ValueError, match='both arguments cannot be cell arrays'):
        times([EYE2], [EYE2])
    with pytest.raises(ValueError, match='both arguments cannot be cell arrays'):
        times([EYE2, EYE2], [EYE2])


@pytest.mark.parametrize('logical', [True, np.True_, np.array([True]), np.array([[True]])])
def test_a_logical_is_not_a_scalar_multiplier(logical):
    """MATLAB refuses `{eye(2),2*eye(2)}.*true`. The scalar branch must not let it in."""
    with pytest.raises(ValueError):
        times([EYE2, 2 * EYE2], logical)


def test_a_larger_sparse_matrix_is_still_refused():
    """A 2x2 sparse multiplier is not a scalar, whatever the list's length."""
    with pytest.raises(ValueError):
        times([EYE2, EYE2], sps.csr_matrix(EYE2))


def test_the_list_is_left_unchanged():
    """MATLAB passes by value."""
    cell = [EYE2.copy(), 2 * EYE2]

    times(cell, 3.0)

    assert np.array_equal(cell[0], EYE2)
    assert np.array_equal(cell[1], 2 * EYE2)


def _as_numbers(value):
    """A nested cell's numbers, whatever holds them."""
    if isinstance(value, list):
        return [_as_numbers(element) for element in value]
    if sps.issparse(value):
        return value.toarray().tolist()
    return np.asarray(value).tolist()


@pytest.mark.parametrize(
    'nested, multiplier, expected',
    [
        ([[1, 2], [3, 4]], 2, [[2, 4], [6, 8]]),
        ([[1, 2], [3, 4]], 2.5, [[2.5, 5.0], [7.5, 10.0]]),
        ([[1, 2], [3, 4]], np.array([2, 3]), [[2, 4], [9, 12]]),
    ],
    ids=['integer', 'float', 'array'],
)
def test_a_nested_cell_is_a_cell_again(nested, multiplier, expected):
    """A list element is a cell, so MATLAB dispatches it to its cell product, and Python must not repeat the list."""
    assert _as_numbers(times(nested, multiplier)) == expected


def test_a_nested_cell_on_the_right_of_a_scalar():
    assert _as_numbers(times(2, [[1, 2], [3, 4]])) == [[2, 4], [6, 8]]


def test_a_nested_cell_of_matrices():
    answer = times([[np.eye(2)], [2 * np.eye(2)]], 3)
    assert len(answer) == 2 and len(answer[0]) == 1 and len(answer[1]) == 1
    assert np.array_equal(answer[0][0], 3 * np.eye(2))
    assert np.array_equal(answer[1][0], 6 * np.eye(2))


def test_a_nested_cell_by_a_one_element_sparse():
    answer = times([[1, 2], [3, 4]], sps.csr_matrix([[2.0]]))
    assert _as_numbers(answer) == [[[[2.0]], [[4.0]]], [[[6.0]], [[8.0]]]]
