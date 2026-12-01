"""Tests for kernel/overloads/polyadic/suffix.py.

Target: src/spintropy/kernel/overloads/polyadic/suffix.py

`suffix.m` tests `isscalar(a)`, and a 1x1 array is a scalar in MATLAB, dense or
sparse. `np.isscalar` is false for every array, so a test written with it would
send a 1x1 or a 0-d array to the dimension check, which raises.

MATLAB R2025b, with
`P4=polyadic({{eye(2),eye(2)}})` and `Pcol=polyadic({{[1;2],[1;0]}})`:

    suffix(P4,2)          ->  first core eye(2), second 2*eye(2), no suffix
    suffix(P4,sparse(2))  ->  first core eye(2), second 2*eye(2), no suffix
    suffix(Pcol,2)        ->  first core [1;2], second [2;0], no suffix
    suffix(P4,eye(2))     ->  error 'matrix dimension mismatch.'

A 1x1 or a flat one-element array after a one-column polyadic gives a suffix
standing for the same matrix: an array that the dimension check passes stays a
suffix.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Polyadic
from spintropy.kernel.overloads.polyadic.suffix import suffix

EYE2 = np.eye(2)
ONE_ELEMENT = [np.array(2.0), np.array([2.0]), np.array([[2.0]]), sps.csr_matrix([[2.0]])]


@pytest.mark.parametrize('scalar', ONE_ELEMENT)
def test_a_one_element_array_scales_the_last_core(scalar):
    """`suffix(P4,2)`, as MATLAB returned it, and exactly what the number 2 gives."""
    result = suffix(Polyadic([[EYE2, EYE2]]), scalar)
    from_the_number = suffix(Polyadic([[EYE2, EYE2]]), 2.0)

    assert np.array_equal(result.cores[0][0], EYE2)
    assert np.array_equal(result.cores[0][1], 2.0 * EYE2)
    assert result.suffix == []
    assert np.array_equal(_dense(result), _dense(from_the_number))
    assert np.array_equal(_dense(result), 2.0 * np.eye(4))


@pytest.mark.parametrize('scalar', ONE_ELEMENT)
def test_a_one_element_array_scales_the_last_core_of_every_term(scalar):
    """The loop runs over the terms, each scaled once."""
    first = np.array([[1.0, 2.0], [3.0, 4.0]])
    second = np.array([[0.0, 1.0], [1.0, 0.0]])
    polyadic = Polyadic([[first, second], [second, first]])

    result = suffix(polyadic, scalar)

    assert np.array_equal(_dense(result), 2.0 * _dense(polyadic))


def test_a_complex_1x1_array_keeps_its_imaginary_part():
    """The value is taken whole."""
    result = suffix(Polyadic([[EYE2, EYE2]]), np.array([[1.5 - 2.0j]]))

    assert np.array_equal(_dense(result), (1.5 - 2.0j) * np.eye(4))


def test_a_0d_array_scales_a_polyadic_of_one_column():
    """`suffix(Pcol,2)`, as MATLAB returned it: a 0-d array has no first dimension to compare."""
    result = suffix(Polyadic([[np.array([[1.0], [2.0]]), np.array([[1.0], [0.0]])]]), np.array(2.0))

    assert np.array_equal(result.cores[0][1], np.array([[2.0], [0.0]]))
    assert result.suffix == []


@pytest.mark.parametrize('one_element', [np.array([[2.0]]), np.array([2.0]), sps.csr_matrix([[2.0]])])
def test_an_array_the_dimension_check_passes_gives_what_it_gave(one_element):
    """After a one-column polyadic these worked, as a suffix standing for the same matrix."""
    result = suffix(Polyadic([[np.array([[1.0], [2.0]]), np.array([[1.0], [0.0]])]]), one_element)

    assert len(result.suffix) == 1
    assert result.suffix[0] is one_element
    assert np.array_equal(result.cores[0][1], np.array([[1.0], [0.0]]))


def test_a_number_answers_as_it_did():
    """The scalar branch, for a Python number."""
    result = suffix(Polyadic([[EYE2, EYE2]]), 2.0)

    assert np.array_equal(result.cores[0][1], 2.0 * EYE2)
    assert result.suffix == []


def test_a_conforming_matrix_stays_a_suffix():
    """Anything larger than 1x1 is attached, behind what is there."""
    first_suffix = np.arange(8.0).reshape(4, 2)
    second_suffix = np.arange(6.0).reshape(2, 3)

    result = suffix(suffix(Polyadic([[EYE2, EYE2]]), first_suffix), second_suffix)

    assert len(result.suffix) == 2
    assert np.array_equal(result.suffix[0], first_suffix)
    assert result.suffix[1] is second_suffix


def test_a_matrix_of_the_wrong_size_is_refused():
    """`suffix(P4,eye(2))`, as MATLAB refused it."""
    with pytest.raises(ValueError, match='matrix dimension mismatch'):
        suffix(Polyadic([[EYE2, EYE2]]), EYE2)


@pytest.mark.parametrize('logical', [np.array([[True]]), sps.csr_matrix([[True]])], ids=['dense', 'sparse'])
def test_a_logical_1x1_is_a_scalar(logical):
    """The `.m` asks `isscalar` and not `isnumeric`, so a true multiplies the core by 1, in MATLAB and here."""
    answer = suffix(Polyadic([[EYE2, EYE2]]), logical)
    assert answer.shape == (4, 4)
    assert float(answer.cores[0][-1][0, 0]) == 1.0
    assert not answer.suffix


def test_a_one_element_array_leaves_a_polyadic_that_can_report_its_size():
    """The value is unwrapped to a Python number, so a number among the cores can still be sized."""
    assert suffix(Polyadic([[EYE2, 2.0]]), np.array([[2.0]])).shape == (2, 2)


def test_the_first_argument_must_be_a_polyadic():
    """The grumble of the `.m`."""
    with pytest.raises(ValueError, match='p must be a Polyadic'):
        suffix(EYE2, 2.0)


def test_the_polyadic_is_left_unchanged():
    """MATLAB passes by value."""
    polyadic = Polyadic([[EYE2.copy(), EYE2.copy()]])

    suffix(polyadic, np.array([[2.0]]))

    assert np.array_equal(polyadic.cores[0][1], EYE2)
    assert polyadic.suffix == []


def _dense(polyadic):
    """The matrix a polyadic stands for, opened with NumPy alone: a sum of Kronecker products."""
    matrix = 0
    for term in polyadic.cores:
        kron_product = term[0]
        for core in term[1:]:
            kron_product = np.kron(kron_product, core)
        matrix = matrix + kron_product
    return matrix
