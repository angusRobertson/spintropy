"""Tests for kernel/overloads/struct/mtimes.py.

Target: src/spintropy/kernel/overloads/struct/mtimes.py

`M*str_in.(fname)` in the `.m` is MATLAB's one `*`, which scales when either
operand is 1x1, a 1x1 sparse matrix included. A body that admitted only numbers
and dense arrays as scalars would send a 1x1 sparse operand to `a @ b`, which
raises a dimension mismatch.

MATLAB R2025b:

    sparse(2)*struct('a',eye(3))              ->  a = 2*eye(3), sparse
    eye(3)*struct('a',sparse(2))              ->  a = 2*eye(3), sparse
    sparse(2)*struct('a',{{eye(2),2*eye(2)}}) ->  a = {2*eye(2), 4*eye(2)}, both sparse
    sparse(2)*struct('a',struct('b',eye(3)))  ->  a.b = 2*eye(3), sparse
    sparse(2)*struct('a',3)                   ->  a = 6, sparse
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy.kernel.overloads.struct.mtimes import mtimes

EYE3 = np.eye(3)
SPARSE_TWO = sps.csr_matrix([[2.0]])


def test_a_1x1_sparse_multiplier_scales_a_field_to_a_sparse_matrix():
    """`sparse(2)*struct('a',eye(3))`, as MATLAB returned it."""
    result = mtimes(SPARSE_TWO, {'a': EYE3})

    assert sps.issparse(result['a'])
    assert np.array_equal(result['a'].toarray(), 2 * EYE3)


def test_a_1x1_sparse_field_scales_the_multiplier():
    """`eye(3)*struct('a',sparse(2))`, as MATLAB returned it."""
    result = mtimes(EYE3, {'a': SPARSE_TWO})

    assert sps.issparse(result['a'])
    assert np.array_equal(result['a'].toarray(), 2 * EYE3)


def test_a_1x1_sparse_multiplier_reaches_a_cell_field():
    """`sparse(2)*struct('a',{{eye(2),2*eye(2)}})`, as MATLAB returned it."""
    result = mtimes(SPARSE_TWO, {'a': [np.eye(2), 2 * np.eye(2)]})

    assert all(sps.issparse(element) for element in result['a'])
    assert np.array_equal(result['a'][0].toarray(), 2 * np.eye(2))
    assert np.array_equal(result['a'][1].toarray(), 4 * np.eye(2))


def test_a_1x1_sparse_multiplier_reaches_a_nested_structure():
    """`sparse(2)*struct('a',struct('b',eye(3)))`, as MATLAB returned it."""
    result = mtimes(SPARSE_TWO, {'a': {'b': EYE3}})

    assert sps.issparse(result['a']['b'])
    assert np.array_equal(result['a']['b'].toarray(), 2 * EYE3)


def test_a_1x1_sparse_multiplier_of_a_number_stays_sparse():
    """`sparse(2)*struct('a',3)` is a sparse 6, as it was before this operand counted as a scalar."""
    result = mtimes(SPARSE_TWO, {'a': 3.0})

    assert sps.issparse(result['a'])
    assert result['a'].toarray().item() == 6.0


def test_the_scaled_values_equal_those_of_the_plain_scalar():
    """f(1x1 sparse) and f(scalar) hold the same numbers."""
    field = np.array([[1.0, 2.0j], [3.0, 4.0]])

    scaled_by_sparse = mtimes(sps.csr_matrix([[1.5 - 2.0j]]), {'a': field})
    scaled_by_number = mtimes(1.5 - 2.0j, {'a': field})

    assert np.array_equal(scaled_by_sparse['a'].toarray(), scaled_by_number['a'])


@pytest.mark.parametrize('scalar', [2.0, 2, np.float64(2.0), np.array(2.0), np.array([2.0]), np.array([[2.0]])])
def test_a_dense_scalar_scales_to_a_dense_matrix(scalar):
    """Every spelling of a dense scalar gives the same dense matrix."""
    result = mtimes(scalar, {'a': EYE3})

    assert isinstance(result['a'], np.ndarray)
    assert np.array_equal(result['a'], 2 * EYE3)


def test_a_1x1_sparse_that_is_a_matrix_factor_keeps_todays_answer():
    """Where the matrix product exists its answer stands."""
    result = mtimes(SPARSE_TWO, {'a': np.ones((1, 3))})

    assert isinstance(result['a'], np.ndarray)
    assert np.array_equal(result['a'], 2 * np.ones((1, 3)))


def test_a_larger_sparse_multiplier_stays_a_matrix_product():
    """Anything larger than 1x1 is multiplied, and the row-column order is visible in the answer."""
    left = np.array([[1.0, 2.0], [3.0, 4.0]])
    right = np.array([[0.0, 1.0], [5.0, 0.0]])

    assert np.array_equal(mtimes(sps.csr_matrix(left), {'a': right})['a'], left @ right)


def test_a_logical_1x1_sparse_is_not_a_scalar():
    """A logical is not numeric in MATLAB, so mtimes() takes it as a matrix, which cannot conform."""
    with pytest.raises(ValueError):
        mtimes(sps.csr_matrix([[True]]), {'a': EYE3})


@pytest.mark.parametrize('field', [np.True_, None, 'text'])
def test_a_field_that_is_not_a_matrix_meets_the_product_beside_a_1x1_sparse(field):
    """A 1x1 sparse scales matrices: a 0-d object raises in `a @ b`, as it did."""
    with pytest.raises((ValueError, TypeError)):
        mtimes(sps.csr_matrix([[2.0]]), {'a': field})


def test_the_grumble_refuses_what_the_m_file_refuses():
    """Its two checks."""
    with pytest.raises(ValueError, match='the first argument must be numeric'):
        mtimes('not numeric', {'a': EYE3})
    with pytest.raises(ValueError, match='the second argument must be a structure'):
        mtimes(2.0, [EYE3])


def test_a_struct_reaches_the_nested_cell():
    """A list field goes to the cell product, which takes a list element as a cell again."""
    answer = mtimes(2, {'a': [[1, 2]]})
    assert [[np.asarray(element).item() for element in row] for row in answer['a']] == [[2, 4]]
