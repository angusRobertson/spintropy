"""Tests for kernel/overloads/polyadic/prefix.py.

Target: src/spintropy/kernel/overloads/polyadic/prefix.py

`prefix.m` tests `isscalar(a)`, and a 1x1 array is a scalar in MATLAB, dense or
sparse. `np.isscalar` is false for every array, so a test written with it would
send a 1x1 or a 0-d array to the dimension check, which raises.

MATLAB R2025b, with
`P4=polyadic({{eye(2),eye(2)}})` and `Prow=polyadic({{[1 2],[1 0]}})`:

    prefix(2,P4)          ->  first core 2*eye(2), second eye(2), no prefix
    prefix(sparse(2),P4)  ->  first core 2*eye(2), second eye(2), no prefix
    prefix(2,Prow)        ->  first core [2 4], second [1 0], no prefix
    prefix(eye(2),P4)     ->  error 'matrix dimension mismatch.'

A 1x1 array before a one-row polyadic gives a prefix standing for the same
matrix: a 1x1 array that the dimension check passes stays a prefix.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Polyadic
from spintropy.kernel.overloads.polyadic.prefix import prefix

EYE2 = np.eye(2)
ONE_ELEMENT = [np.array(2.0), np.array([2.0]), np.array([[2.0]]), sps.csr_matrix([[2.0]])]


@pytest.mark.parametrize('scalar', ONE_ELEMENT)
def test_a_one_element_array_scales_the_first_core(scalar):
    """`prefix(2,P4)`, as MATLAB returned it, and exactly what the number 2 gives."""
    result = prefix(scalar, Polyadic([[EYE2, EYE2]]))
    from_the_number = prefix(2.0, Polyadic([[EYE2, EYE2]]))

    assert np.array_equal(result.cores[0][0], 2.0 * EYE2)
    assert np.array_equal(result.cores[0][1], EYE2)
    assert result.prefix == []
    assert np.array_equal(_dense(result), _dense(from_the_number))
    assert np.array_equal(_dense(result), 2.0 * np.eye(4))


@pytest.mark.parametrize('scalar', ONE_ELEMENT)
def test_a_one_element_array_scales_the_first_core_of_every_term(scalar):
    """The loop runs over the terms, each scaled once."""
    first = np.array([[1.0, 2.0], [3.0, 4.0]])
    second = np.array([[0.0, 1.0], [1.0, 0.0]])
    polyadic = Polyadic([[first, second], [second, first]])

    result = prefix(scalar, polyadic)

    assert np.array_equal(_dense(result), 2.0 * _dense(polyadic))


def test_a_complex_1x1_array_keeps_its_imaginary_part():
    """The value is taken whole."""
    result = prefix(np.array([[1.5 - 2.0j]]), Polyadic([[EYE2, EYE2]]))

    assert np.array_equal(_dense(result), (1.5 - 2.0j) * np.eye(4))


def test_a_0d_or_flat_array_scales_a_polyadic_of_one_row():
    """`prefix(2,Prow)`, as MATLAB returned it: the dimension check refused these two even here."""
    for scalar in (np.array(2.0), np.array([2.0])):
        result = prefix(scalar, Polyadic([[np.array([[1.0, 2.0]]), np.array([[1.0, 0.0]])]]))

        assert np.array_equal(result.cores[0][0], np.array([[2.0, 4.0]]))
        assert result.prefix == []


@pytest.mark.parametrize('one_by_one', [np.array([[2.0]]), sps.csr_matrix([[2.0]])])
def test_a_1x1_array_the_dimension_check_passes_gives_what_it_gave(one_by_one):
    """A 1x1 before a one-row polyadic worked, as a prefix standing for the same matrix."""
    result = prefix(one_by_one, Polyadic([[np.array([[1.0, 2.0]]), np.array([[1.0, 0.0]])]]))

    assert len(result.prefix) == 1
    assert result.prefix[0] is one_by_one
    assert np.array_equal(result.cores[0][0], np.array([[1.0, 2.0]]))
    assert np.array_equal(_dense(result), np.array([[2.0, 0.0, 4.0, 0.0]]))


def test_a_number_answers_as_it_did():
    """The scalar branch, for a Python number."""
    result = prefix(2.0, Polyadic([[EYE2, EYE2]]))

    assert np.array_equal(result.cores[0][0], 2.0 * EYE2)
    assert result.prefix == []


def test_a_conforming_matrix_stays_a_prefix():
    """Anything larger than 1x1 is attached, in front of what is there."""
    first_prefix = np.arange(8.0).reshape(2, 4)
    second_prefix = np.arange(6.0).reshape(3, 2)

    result = prefix(second_prefix, prefix(first_prefix, Polyadic([[EYE2, EYE2]])))

    assert len(result.prefix) == 2
    assert result.prefix[0] is second_prefix
    assert np.array_equal(result.prefix[1], first_prefix)


def test_a_matrix_of_the_wrong_size_is_refused():
    """`prefix(eye(2),P4)`, as MATLAB refused it."""
    with pytest.raises(ValueError, match='matrix dimension mismatch'):
        prefix(EYE2, Polyadic([[EYE2, EYE2]]))


@pytest.mark.parametrize('logical', [np.array([[True]]), sps.csr_matrix([[True]])], ids=['dense', 'sparse'])
def test_a_logical_1x1_is_a_scalar(logical):
    """The `.m` asks `isscalar` and not `isnumeric`, so a true multiplies the core by 1, in MATLAB and here."""
    answer = prefix(logical, Polyadic([[EYE2, EYE2]]))
    assert answer.shape == (4, 4)
    assert float(answer.cores[0][0][0, 0]) == 1.0
    assert not answer.prefix


def test_a_one_element_array_leaves_a_polyadic_that_can_report_its_size():
    """The value is unwrapped to a Python number, so a number among the cores can still be sized."""
    assert prefix(np.array([[2.0]]), Polyadic([[2.0, EYE2]])).shape == (2, 2)


def test_the_second_argument_must_be_a_polyadic():
    """The grumble of the `.m`."""
    with pytest.raises(ValueError, match='p must be a Polyadic'):
        prefix(2.0, EYE2)


def test_the_polyadic_is_left_unchanged():
    """MATLAB passes by value."""
    polyadic = Polyadic([[EYE2.copy(), EYE2.copy()]])

    prefix(np.array([[2.0]]), polyadic)

    assert np.array_equal(polyadic.cores[0][0], EYE2)
    assert polyadic.prefix == []


def _dense(polyadic):
    """The matrix a polyadic stands for, opened with NumPy alone."""

    # A sum of Kronecker products
    matrix = 0
    for term in polyadic.cores:
        kron_product = term[0]
        for core in term[1:]:
            kron_product = np.kron(kron_product, core)
        matrix = matrix + kron_product

    # Between its prefixes
    for prefix_matrix in reversed(polyadic.prefix):
        matrix = (prefix_matrix.toarray() if sps.issparse(prefix_matrix) else prefix_matrix) @ matrix
    return matrix
