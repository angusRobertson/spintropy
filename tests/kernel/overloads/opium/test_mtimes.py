"""Tests for kernel/overloads/opium/mtimes.py.

Target: src/spintropy/kernel/overloads/opium/mtimes.py

`mtimes.m` tests `isnumeric(a)&&isscalar(a)`, and a 1x1 array is a scalar in
MATLAB. `np.isscalar` is false for every array, so a test written with it would
send a 1x1 or a 0-d array to the matrix branch, which raises.

MATLAB R2025b:

    [2]*opium(3,1)        ->  opium(3,2)
    opium(3,1)*[2]        ->  opium(3,2)
    sparse(2)*opium(3,1)  ->  opium(3,2), its coefficient a sparse 2
    opium(3,1)*sparse(2)  ->  opium(3,2), its coefficient a sparse 2
    [2]*opium(1,3)        ->  opium(1,6)
    true*opium(3,1)       ->  error 'operands must be either numeric or opium objects.'
    eye(2)*opium(3,3)     ->  error 'matrix dimensions are not consistent.'

A 1x1 array beside a 1x1 opium gives a matrix of the same value: a 1x1 array
that the matrix branch can take stays there.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium
from spintropy.kernel.overloads.opium.mtimes import mtimes
from spintropy.kernel.overloads.opium.opium import _opium_mtimes

ONE_ELEMENT_DENSE = [np.array(2.0), np.array([2.0]), np.array([[2.0]])]
ONE_ELEMENT = [*ONE_ELEMENT_DENSE, sps.csr_matrix([[2.0]])]


@pytest.mark.parametrize('scalar', ONE_ELEMENT)
def test_a_one_element_array_on_the_left_rescales_the_opium(scalar):
    """`[2]*opium(3,1)`, as MATLAB returned it, and equal to the plain number's answer."""
    product = mtimes(scalar, Opium(3, 5))

    assert isinstance(product, Opium)
    assert product.dim == 3
    assert product.coeff == mtimes(2.0, Opium(3, 5)).coeff == 10


@pytest.mark.parametrize('scalar', ONE_ELEMENT)
def test_a_one_element_array_on_the_right_rescales_the_opium(scalar):
    """`opium(3,1)*[2]`, as MATLAB returned it, and equal to the plain number's answer."""
    product = mtimes(Opium(3, 5), scalar)

    assert isinstance(product, Opium)
    assert product.dim == 3
    assert product.coeff == mtimes(Opium(3, 5), 2.0).coeff == 10


@pytest.mark.parametrize('scalar', ONE_ELEMENT)
def test_the_new_coefficient_is_a_number_not_an_array(scalar):
    """A coefficient of a 1x1 array would broadcast in the next product."""
    assert np.ndim(mtimes(scalar, Opium(3, 1)).coeff) == 0
    assert np.ndim(mtimes(Opium(3, 1), scalar).coeff) == 0


def test_a_complex_one_element_array_keeps_its_imaginary_part():
    """The value is taken whole."""
    assert mtimes(np.array([[1.0 + 2.0j]]), Opium(3, 2)).coeff == 2.0 + 4.0j
    assert mtimes(Opium(3, 2), sps.csr_matrix([[1.0 + 2.0j]])).coeff == 2.0 + 4.0j


def test_a_0d_array_beside_a_1x1_opium_rescales_it():
    """A 0-d array has no matrix branch to fall back on, at any size of opium."""
    assert isinstance(mtimes(np.array(2.0), Opium(1, 3)), Opium)
    assert isinstance(mtimes(Opium(1, 3), np.array(2.0)), Opium)
    assert mtimes(np.array(2.0), Opium(1, 3)).coeff == 6.0


def test_a_flat_one_element_array_on_the_left_of_a_1x1_opium_rescales_it():
    """Its second dimension does not exist, so the matrix branch raised here too."""
    product = mtimes(np.array([2.0]), Opium(1, 3))

    assert isinstance(product, Opium)
    assert product.coeff == 6.0


@pytest.mark.parametrize(
    ('call', 'expected_type', 'expected_shape'),
    [
        (lambda: mtimes(np.array([[2.0]]), Opium(1, 3)), np.ndarray, (1, 1)),
        (lambda: mtimes(Opium(1, 3), np.array([[2.0]])), np.ndarray, (1, 1)),
        (lambda: mtimes(Opium(1, 3), np.array([2.0])), np.ndarray, (1,)),
        (lambda: mtimes(sps.csr_matrix([[2.0]]), Opium(1, 3)), sps.csr_matrix, (1, 1)),
        (lambda: mtimes(Opium(1, 3), sps.csr_matrix([[2.0]])), sps.csr_matrix, (1, 1)),
    ],
)
def test_a_one_element_array_the_matrix_branch_takes_gives_what_it_gave(call, expected_type, expected_shape):
    """A one-element array or sparse matrix that the matrix branch can take stays there.

    The product has that operand's type and shape, and the value 6.
    """
    product = call()

    assert isinstance(product, expected_type)
    assert product.shape == expected_shape
    assert (product.toarray() if sps.issparse(product) else product).reshape(-1)[0] == 6.0


def test_a_matrix_stays_a_matrix_product():
    """A 2x2 multiplier is scaled by the opium's coefficient and comes back a matrix."""
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]])

    assert np.array_equal(mtimes(matrix, Opium(2, 3)), 3 * matrix)
    assert np.array_equal(mtimes(Opium(2, 3), matrix), 3 * matrix)
    assert np.array_equal(mtimes(sps.csr_matrix(matrix), Opium(2, 3)).toarray(), 3 * matrix)


def test_a_matrix_of_the_wrong_size_is_refused():
    """`eye(2)*opium(3,3)`, as MATLAB refused it, on both sides."""
    with pytest.raises(ValueError, match='matrix dimensions are not consistent'):
        mtimes(np.eye(2), Opium(3, 3))
    with pytest.raises(ValueError, match='matrix dimensions are not consistent'):
        mtimes(Opium(3, 3), np.eye(2))
    with pytest.raises(ValueError, match='matrix dimensions are not consistent'):
        mtimes(Opium(2, 1), Opium(3, 1))


def test_a_number_and_two_opia_answer_as_they_did():
    """The branches the scalar test does not concern."""
    assert mtimes(2.0, Opium(3, 5)).coeff == 10.0
    assert mtimes(Opium(3, 5), 2).coeff == 10
    assert mtimes(Opium(3, 5), Opium(3, 2)).coeff == 10


@pytest.mark.parametrize('logical', [np.array([[True]]), sps.csr_matrix([[True]])])
def test_a_logical_1x1_does_not_rescale_the_opium(logical):
    """`true*opium(3,1)` is refused by MATLAB, because a logical is not numeric, and mtimes() raises."""
    with pytest.raises(ValueError):
        mtimes(logical, Opium(3, 1))
    with pytest.raises(ValueError):
        mtimes(Opium(3, 1), logical)


def test_operands_that_are_neither_numeric_nor_opium_are_refused():
    """The `.m`'s last line, which must not be preceded by a read of the other operand's dim."""
    with pytest.raises(ValueError, match='operands must be either numeric or opium objects'):
        mtimes(None, None)
    with pytest.raises(ValueError, match='operands must be either numeric or opium objects'):
        mtimes(None, Opium(3, 1))
    with pytest.raises(ValueError, match='operands must be either numeric or opium objects'):
        mtimes(Opium(3, 1), None)


@pytest.mark.parametrize('operand', [*ONE_ELEMENT, 2.0, np.eye(3)])
def test_this_file_and_the_class_method_are_one_answer(operand):
    """`opium.py` carries a second copy of this ladder for its operators, and only this keeps them together."""
    for left, right in ((operand, Opium(3, 5)), (Opium(3, 5), operand)):
        from_mtimes = mtimes(left, right)
        from_method = _opium_mtimes(left, right)

        assert type(from_mtimes) is type(from_method)
        if isinstance(from_mtimes, Opium):
            assert from_mtimes.coeff == from_method.coeff
        else:
            assert np.array_equal(from_mtimes, from_method)
