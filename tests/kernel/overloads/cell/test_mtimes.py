"""Tests for kernel/overloads/cell/mtimes.py.

Target: src/spintropy/kernel/overloads/cell/mtimes.py

MATLAB has one `*`, which scales when either operand is 1x1, and a 1x1 sparse
matrix is 1x1: `isscalar(sparse(2))` is true. A body that admitted only numbers
and dense arrays as scalars would send a 1x1 sparse operand to `a @ b`, which
raises a dimension mismatch.

MATLAB R2025b:

    {eye(2),2*eye(2)}*sparse(2)  ->  {2*eye(2), 4*eye(2)}, both sparse
    sparse(2)*{eye(2),2*eye(2)}  ->  {2*eye(2), 4*eye(2)}, both sparse
    {sparse(2)}*eye(2)           ->  {2*eye(2)}, sparse
    eye(2)*{sparse(2)}           ->  {2*eye(2)}, sparse
    {eye(2),2*eye(2)}*[2]        ->  {2*eye(2), 4*eye(2)}, both full
    {sparse(2)}*3                ->  {6}, sparse
    sparse(true)*{eye(2)}        ->  error 'A must be either numeric or a cell array.'
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.cell.mtimes import mtimes

EYE2 = np.eye(2)
SPARSE_TWO = sps.csr_matrix([[2.0]])


def test_a_1x1_sparse_on_the_right_scales_every_cell_to_a_sparse_matrix():
    """`{eye(2),2*eye(2)}*sparse(2)`, as MATLAB returned it."""
    product = mtimes([EYE2, 2 * EYE2], SPARSE_TWO)

    assert len(product) == 2
    assert all(sps.issparse(element) for element in product)
    assert np.array_equal(product[0].toarray(), 2 * EYE2)
    assert np.array_equal(product[1].toarray(), 4 * EYE2)


def test_a_1x1_sparse_on_the_left_scales_every_cell_to_a_sparse_matrix():
    """`sparse(2)*{eye(2),2*eye(2)}`, as MATLAB returned it."""
    product = mtimes(SPARSE_TWO, [EYE2, 2 * EYE2])

    assert len(product) == 2
    assert all(sps.issparse(element) for element in product)
    assert np.array_equal(product[0].toarray(), 2 * EYE2)
    assert np.array_equal(product[1].toarray(), 4 * EYE2)


def test_a_1x1_sparse_inside_the_cell_scales_the_multiplier():
    """`{sparse(2)}*eye(2)` and `eye(2)*{sparse(2)}`, as MATLAB returned them."""
    from_the_right = mtimes([SPARSE_TWO], EYE2)
    from_the_left = mtimes(EYE2, [SPARSE_TWO])

    assert sps.issparse(from_the_right[0]) and sps.issparse(from_the_left[0])
    assert np.array_equal(from_the_right[0].toarray(), 2 * EYE2)
    assert np.array_equal(from_the_left[0].toarray(), 2 * EYE2)


def test_the_scaled_values_equal_those_of_the_plain_scalar():
    """f(1x1 sparse) and f(scalar) hold the same numbers, whatever the operand's element type."""
    cell = [np.array([[1.0, 2.0j], [3.0, 4.0]]), sps.csc_matrix(np.array([[0.0, 5.0], [-1.0, 2.0]]))]

    scaled_by_sparse = mtimes(cell, sps.csr_matrix([[1.5 - 2.0j]]))
    scaled_by_number = mtimes(cell, 1.5 - 2.0j)

    assert np.array_equal(scaled_by_sparse[0].toarray(), scaled_by_number[0])
    assert np.array_equal(scaled_by_sparse[1].toarray(), scaled_by_number[1].toarray())


def test_a_1x1_sparse_scales_a_rectangular_matrix_it_cannot_multiply():
    """A 1x3 times a 1x1 is a product MATLAB takes as a scaling, and so does mtimes()."""
    product = mtimes([sps.csr_matrix([[1.0, 2.0, 3.0]])], SPARSE_TWO)

    assert sps.issparse(product[0])
    assert np.array_equal(product[0].toarray(), np.array([[2.0, 4.0, 6.0]]))


def test_a_1x1_sparse_scales_an_opium_and_a_polyadic_cell():
    """Both classes answer a number, so the scaling stays in their own class."""
    product = mtimes(SPARSE_TWO, [Opium(3, 5), Polyadic([[EYE2, EYE2]])])

    assert isinstance(product[0], Opium)
    assert product[0].dim == 3
    assert product[0].coeff == 10
    assert isinstance(product[1], Polyadic)
    assert np.array_equal(product[1].cores[0][0], 2 * EYE2)


def test_a_1x1_sparse_that_is_a_matrix_factor_keeps_todays_answer():
    """Where the matrix product exists its answer stands: a 1x1 times a 1x3 is the same numbers either way."""
    product = mtimes([SPARSE_TWO], np.ones((1, 3)))

    assert isinstance(product[0], np.ndarray)
    assert np.array_equal(product[0], 2 * np.ones((1, 3)))


def test_a_1x1_sparse_times_a_number_stays_sparse():
    """`{sparse(2)}*3` is a sparse 6, as it was before this operand counted as a scalar."""
    from_the_right = mtimes([SPARSE_TWO], 3.0)
    from_the_left = mtimes(3.0, [SPARSE_TWO])

    assert sps.issparse(from_the_right[0]) and sps.issparse(from_the_left[0])
    assert from_the_right[0].toarray().item() == 6.0
    assert from_the_left[0].toarray().item() == 6.0


@pytest.mark.parametrize('scalar', [2.0, 2, np.float64(2.0), np.array(2.0), np.array([2.0]), np.array([[2.0]])])
def test_a_dense_scalar_scales_to_a_dense_matrix(scalar):
    """Every spelling of a dense scalar gives the same dense matrices, on either side."""
    from_the_right = mtimes([EYE2, 2 * EYE2], scalar)
    from_the_left = mtimes(scalar, [EYE2, 2 * EYE2])

    for product in (from_the_right, from_the_left):
        assert isinstance(product[0], np.ndarray)
        assert np.array_equal(product[0], 2 * EYE2)
        assert np.array_equal(product[1], 4 * EYE2)


def test_a_larger_sparse_matrix_stays_a_matrix_product():
    """Anything larger than 1x1 is multiplied, and the row-column order is visible in the answer."""
    left = np.array([[1.0, 2.0], [3.0, 4.0]])
    right = np.array([[0.0, 1.0], [5.0, 0.0]])

    assert np.array_equal(mtimes([left], sps.csr_matrix(right))[0], left @ right)
    assert np.array_equal(mtimes(sps.csr_matrix(left), [right])[0], left @ right)


def test_a_logical_1x1_sparse_is_not_a_scalar():
    """MATLAB refuses `sparse(true)*{eye(2)}`, because a logical is not numeric, and mtimes() raises."""
    with pytest.raises(ValueError):
        mtimes(sps.csr_matrix([[True]]), [EYE2])


@pytest.mark.parametrize('operand', [np.True_, None, 'text'])
def test_what_is_not_a_matrix_meets_the_product_beside_a_1x1_sparse(operand):
    """A 1x1 sparse scales matrices: a 0-d object raises in `a @ b`, on either side, as it did."""
    with pytest.raises((ValueError, TypeError)):
        mtimes(SPARSE_TWO, [operand])
    with pytest.raises((ValueError, TypeError)):
        mtimes([operand], SPARSE_TWO)


def test_the_operands_are_left_unchanged():
    """MATLAB passes by value; the cell and the multiplier must survive."""
    cell = [EYE2.copy()]
    multiplier = SPARSE_TWO.copy()

    mtimes(cell, multiplier)

    assert np.array_equal(cell[0], EYE2)
    assert multiplier.toarray().item() == 2.0


def test_neither_operand_numeric_is_refused():
    """The `.m`'s last branch and its grumble."""
    with pytest.raises(ValueError, match='at least one argument must be numeric'):
        mtimes([EYE2], [EYE2])
    with pytest.raises(ValueError, match='B must be either numeric or a cell array'):
        mtimes([EYE2], 'not numeric')


def _as_numbers(value):
    """A nested cell's numbers, whatever holds them."""
    if isinstance(value, list):
        return [_as_numbers(element) for element in value]
    if sps.issparse(value):
        return value.toarray().tolist()
    return np.asarray(value).tolist()


@pytest.mark.parametrize('multiplier, expected', [(2, [[2, 4]]), (2.5, [[2.5, 5.0]])], ids=['integer', 'float'])
def test_a_nested_cell_is_a_cell_again(multiplier, expected):
    """A list element is a cell, so MATLAB dispatches it back to its cell product; Python must not repeat it."""
    assert _as_numbers(mtimes([[1, 2]], multiplier)) == expected
    assert _as_numbers(mtimes(multiplier, [[1, 2]])) == expected


def test_a_nested_cell_of_matrices_by_a_number():
    answer = mtimes([[EYE2]], 3)
    assert len(answer[0]) == 1
    assert np.array_equal(answer[0][0], 3 * EYE2)


def test_a_nested_cell_of_matrices_by_a_matrix():
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    answer = mtimes([[EYE2], [2 * EYE2]], swap)
    assert isinstance(answer[0], list) and isinstance(answer[1], list)
    assert np.array_equal(answer[0][0], swap)
    assert np.array_equal(answer[1][0], 2 * swap)


def test_a_nested_cell_by_a_one_element_sparse():
    assert _as_numbers(mtimes(SPARSE_TWO, [[1, 2]])) == [[[[2.0]], [[4.0]]]]
    assert _as_numbers(mtimes([[1, 2]], SPARSE_TWO)) == [[[[2.0]], [[4.0]]]]
