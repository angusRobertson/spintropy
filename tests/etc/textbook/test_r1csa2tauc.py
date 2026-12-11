"""Tests for etc/textbook/r1csa2tauc.py, the correlation time from a longitudinal CSA relaxation rate.

Target: src/spintropy/etc/textbook/r1csa2tauc.py

The answers on non-finite and zero-denominator inputs were measured in MATLAB R2025b.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy import r1csa2tauc, spin


def _no_warnings(*args):
    """The function's answer, with any warning turned into a failure: MATLAB's division warns of nothing."""

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        return r1csa2tauc(*args)


class TestRootsThatStayRealStored:
    """MATLAB's roots stay real unless the square root goes complex, so these return, with no error."""

    @pytest.mark.parametrize('B0', [0, 0.0, -0.0, np.float64(0.0)])
    def test_a_zero_field_returns_two_real_nans(self, B0):
        tauc = _no_warnings(50.0, 200.0, B0, '1H')
        assert tauc.dtype == np.float64
        assert tauc.shape == (2,)
        assert np.all(np.isnan(tauc))

    def test_an_infinite_field_returns_two_real_nans(self):
        assert np.all(np.isnan(_no_warnings(50.0, 200.0, np.inf, '1H')))

    def test_a_nan_rate_returns_two_real_nans(self):
        assert np.all(np.isnan(_no_warnings(np.nan, 200.0, 9.4, '1H')))

    @pytest.mark.parametrize(
        'arguments',
        [
            pytest.param((50.0, 1e160, 9.4), id='an overflowing del_sq'),
            pytest.param((50.0, 200.0, 1e100), id='an overflowing frequency'),
            pytest.param((1e-30, 200.0, 1e-160), id='an underflowing denominator'),
        ],
    )
    def test_an_infinite_long_root_gives_a_zero_short_root(self, arguments):
        np.testing.assert_array_equal(_no_warnings(*arguments, '1H'), [0.0, np.inf])


class TestComplexRoots:
    def test_a_negative_discriminant_raises(self):
        with pytest.raises(ValueError, match='no real solutions'):
            r1csa2tauc(1e9, 1.0, 9.4, '1H')


class TestFiniteRootsKeepTheirValues:
    """Inputs that worked before the zero field was handled give exactly what they gave, to the last bit.

    The expected values are the port's own answers on the package's isotope table.
    """

    @pytest.mark.parametrize(
        'arguments, expected',
        [
            pytest.param((50.0, 200.0, 9.4, '1H'), [2.965008565528941e-19, 0.5333333333333333], id='routine rate'),
            pytest.param((1e-8, 200.0, 9.4, '1H'), [5.930017131057882e-29, 2666666666.6666665], id='tiny rate'),
            pytest.param(
                (0.009080689234266002, 3941.045967110203, 0.2857202540550829, '1H'),
                [2.957787086090648e-21, 57867.06075479611],
                id='complex arithmetic rounds this one differently from real arithmetic',
            ),
        ],
    )
    def test_the_last_bit_holds(self, arguments, expected):
        np.testing.assert_array_equal(r1csa2tauc(*arguments), expected)

    def test_integer_arguments_give_the_float_answer(self):
        np.testing.assert_array_equal(r1csa2tauc(50, 200, 9, '1H'), r1csa2tauc(50.0, 200.0, 9.0, '1H'))


class TestTheEquationItSolves:
    """Independent of the root formula: both roots reproduce the rate, and their product is 1/omega**2."""

    @pytest.mark.parametrize('R1, del_sq, B0', [(50.0, 200.0, 9.4), (0.3, 5e4, 14.1), (2.0, 1e3, 1.0)])
    def test_both_roots_reproduce_the_rate(self, R1, del_sq, B0):
        omega = -B0 * spin('1H')[1]
        for root in r1csa2tauc(R1, del_sq, B0, '1H'):
            rate = (2 / 15) * del_sq * omega**2 * root / (1 + omega**2 * root**2)
            assert rate == pytest.approx(R1, rel=1e-12)

    def test_the_product_of_the_roots_is_the_inverse_square_frequency(self):
        omega = -9.4 * spin('1H')[1]
        tauc = r1csa2tauc(50.0, 200.0, 9.4, '1H')
        assert tauc[0] * tauc[1] == pytest.approx(1 / omega**2, rel=1e-15)

    def test_the_short_root_comes_first(self):
        tauc = r1csa2tauc(50.0, 200.0, 9.4, '1H')
        assert tauc[0] < tauc[1]


class TestTheGrumble:
    @pytest.mark.parametrize(
        'arguments, message',
        [
            pytest.param((0.0, 200.0, 9.4, '1H'), 'R1 must be', id='zero rate'),
            pytest.param((-1.0, 200.0, 9.4, '1H'), 'R1 must be', id='negative rate'),
            pytest.param(('1', 200.0, 9.4, '1H'), 'R1 must be', id='text rate'),
            pytest.param((1.0, 0.0, 9.4, '1H'), 'del_sq must be', id='zero del_sq'),
            pytest.param((1.0, [1.0], 9.4, '1H'), 'del_sq must be', id='list del_sq'),
            pytest.param((1.0, 200.0, 1j, '1H'), 'B0 must be', id='complex field'),
            pytest.param((1.0, 200.0, 9.4, 1), 'isotope must be', id='numeric isotope'),
        ],
    )
    def test_a_bad_argument_is_refused(self, arguments, message):
        with pytest.raises(ValueError, match=message):
            r1csa2tauc(*arguments)


def test_a_single_argument_keeps_the_answer_it_gave():
    """A working input in single precision keeps its bits: the doubles' path is for what is not yet a NumPy float.

    The expected value is the port's own answer on the package's isotope table.
    """
    answer = r1csa2tauc(np.float32(1.1), 200.0, 0.01, '1H')
    np.testing.assert_array_equal(answer, [5.763739500376626e-15, 24.242424033495876])


@pytest.mark.parametrize(
    'R1, del_sq, B0',
    [(np.float32(1.1), 200.0, 9.4), (1.1, np.float32(200.0), 9.4), (1.1, 200.0, np.float32(9.4))],
    ids=['R1', 'del_sq', 'B0'],
)
def test_a_single_argument_answers_as_the_m_does_where_there_is_no_real_solution(R1, del_sq, B0):
    """MATLAB's class rule makes the answer single, and it is [0 Inf] at this field."""
    answer = r1csa2tauc(R1, del_sq, B0, '1H')
    assert answer.dtype == np.float32
    np.testing.assert_array_equal(answer, [0.0, np.inf])
