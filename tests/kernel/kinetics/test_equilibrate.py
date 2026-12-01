"""Tests for kernel/kinetics/equilibrate.py.

Target: src/spintropy/kernel/kinetics/equilibrate.py

For the two-state exchange A <-> B with rates K = [[-1, 2], [1, -2]] the
equilibrium has c_A/c_B = 2 (detailed balance: 1 * c_A = 2 * c_B), and matter
is conserved, so c0 = (1, 0) equilibrates to (2/3, 1/3). That holds without
MATLAB.

The input check must look at K and c0 as they were passed. A complex array cast
to float first has its imaginary part dropped, and the check for a real matrix
then has nothing left to find.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy import equilibrate

K_MESSAGE = 'K must be a real square matrix.'
C0_MESSAGE = 'c0 must be a column vector of non-negative real numbers.'

RATES = np.array([[-1.0, 2.0], [1.0, -2.0]])
START = np.array([[1.0], [0.0]])
EQUILIBRIUM = np.array([[2 / 3], [1 / 3]])


def test_two_state_exchange_reaches_detailed_balance():
    assert np.max(np.abs(equilibrate(RATES, START) - EQUILIBRIUM)) < 1e-14


def test_a_list_for_each_argument_still_works():
    got = equilibrate([[-1.0, 2.0], [1.0, -2.0]], [1.0, 0.0])
    assert np.max(np.abs(got - EQUILIBRIUM)) < 1e-14


def test_a_complex_rate_matrix_is_refused_instead_of_truncated():
    """A cast to float before the check would keep Re(K) and return the equilibrium of the real part."""

    complex_rates = np.array([[-1 + 0.5j, 2], [1, -2]])
    with pytest.raises(ValueError, match=K_MESSAGE):
        equilibrate(complex_rates, START)


def test_a_complex_initial_state_is_refused_instead_of_truncated():
    complex_start = np.array([[1.0 + 0.5j], [0.0]])
    with pytest.raises(ValueError, match=C0_MESSAGE):
        equilibrate(RATES, complex_start)


def test_a_list_holding_a_complex_number_is_refused_with_the_same_message():
    with pytest.raises(ValueError, match=K_MESSAGE):
        equilibrate([[-1 + 0.5j, 2], [1, -2]], START)


def test_complex_dtypes_with_zero_imaginary_parts_still_give_the_real_answer():
    """MATLAB narrows a complex result with no imaginary part, so this input gives the real answer."""

    got = equilibrate(RATES.astype(complex), START.astype(complex))
    assert np.array_equal(got, equilibrate(RATES, START))


def test_a_boolean_rate_matrix_is_refused_as_it_is_not_numeric_to_matlab():
    with pytest.raises(ValueError, match=K_MESSAGE):
        equilibrate(np.zeros((2, 2), dtype=bool), START)


def test_a_negative_concentration_is_still_refused():
    with pytest.raises(ValueError, match=C0_MESSAGE):
        equilibrate(RATES, np.array([[-1.0], [0.0]]))


def test_a_rate_matrix_that_breaks_conservation_is_still_refused():
    with pytest.raises(ValueError, match='conservation of matter'):
        equilibrate(np.array([[-1.0, 2.0], [1.0, -1.0]]), START)


def test_two_independent_exchanges_each_reach_their_own_balance():
    """1 * c1 = 2 * c2 with c1 + c2 = 1, and 3 * c3 = 1 * c4 with c3 + c4 = 4, through the recursion."""

    rates = [[-1, 2, 0, 0], [1, -2, 0, 0], [0, 0, -3, 1], [0, 0, 3, -1]]
    want = [[2 / 3], [1 / 3], [1.0], [3.0]]
    assert np.max(np.abs(equilibrate(rates, [1, 0, 0, 4]) - want)) < 1e-13


def test_a_boolean_initial_state_is_refused_as_it_is_not_numeric_to_matlab():
    with pytest.raises(ValueError, match=C0_MESSAGE):
        equilibrate(RATES, np.array([[True], [False]]))


def test_any_imaginary_part_of_the_rates_is_refused_however_small():
    """MATLAB's isreal has no tolerance."""

    rates = RATES.astype(complex)
    rates[0, 1] += 1e-300j
    with pytest.raises(ValueError, match=K_MESSAGE):
        equilibrate(rates, START)


def test_any_imaginary_part_of_the_initial_state_is_refused_however_small():
    start = START.astype(complex)
    start[1, 0] = 1e-300j
    with pytest.raises(ValueError, match=C0_MESSAGE):
        equilibrate(RATES, start)


def test_a_flat_complex_initial_state_is_refused_like_a_column():
    with pytest.raises(ValueError, match=C0_MESSAGE):
        equilibrate(RATES, np.array([1.0 + 0.5j, 0.0]))


def test_the_rates_are_checked_before_the_initial_state():
    """Both are wrong, and the .m's check reaches the rates first."""

    with pytest.raises(ValueError, match=K_MESSAGE):
        equilibrate(np.array([[-1 + 0.5j, 2], [1, -2]]), np.array([[1.0 + 0.5j], [0.0]]))


def test_a_zero_imaginary_part_reaches_no_cast_that_would_discard_one():
    """The body takes the real part before its cast, so numpy has nothing to warn about."""

    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*[Cc]asting complex.*')
        got = equilibrate(RATES.astype(complex), START.astype(complex))
    assert np.array_equal(got, equilibrate(RATES, START))
