"""Tests for etc/textbook/r2csa2tauc.py, the correlation time from a transverse CSA relaxation rate.

Target: src/spintropy/etc/textbook/r2csa2tauc.py

The reference values were measured in MATLAB R2025b.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy import r2csa2tauc, spin


class TestAZeroField:
    """`omega^(-4)` is Inf in MATLAB and the cubic's roots are three real NaN, with no error."""

    @pytest.mark.parametrize('B0', [0, 0.0, -0.0, np.float64(0.0)])
    def test_a_zero_field_returns_three_real_nans(self, B0):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            tauc = r2csa2tauc(10.0, 200.0, B0, '1H')
        assert tauc.shape == (3,)
        assert np.all(np.isnan(tauc.real))
        assert np.all(tauc.imag == 0)


class TestANonzeroField:
    def test_the_three_roots_are_matlabs(self):
        expected = [
            5.0826285133163662e-20,
            1.9062062367496677e-20 + 5.2605525639679817e-10j,
            1.9061874670257504e-20 - 5.2605525639679817e-10j,
        ]
        tauc = r2csa2tauc(10.0, 200.0, 9.4, '1H')
        assert tauc[0].real == pytest.approx(expected[0].real, rel=1e-12)
        np.testing.assert_allclose(tauc[1:], expected[1:], rtol=1e-14, atol=0)

    def test_every_root_reproduces_the_rate(self):
        """Independent of the root formulae: `R2 = (del_sq/45)*omega^2*(4*tauc + 3*tauc/(1 + omega^2*tauc^2))`."""
        omega = -9.4 * spin('1H')[1]
        for root in r2csa2tauc(10.0, 200.0, 9.4, '1H'):
            rate = (200.0 / 45) * omega**2 * (4 * root + 3 * root / (1 + omega**2 * root**2))
            assert rate == pytest.approx(10.0, rel=1e-3, abs=1e-3)

    def test_integer_arguments_give_the_float_answer(self):
        np.testing.assert_array_equal(r2csa2tauc(10, 200, 9, '1H'), r2csa2tauc(10.0, 200.0, 9.0, '1H'))


class TestTheGrumble:
    @pytest.mark.parametrize(
        'arguments, message',
        [
            pytest.param((0.0, 200.0, 9.4, '1H'), 'R2 must be', id='zero rate'),
            pytest.param((-1.0, 200.0, 9.4, '1H'), 'R2 must be', id='negative rate'),
            pytest.param((1.0, 0.0, 9.4, '1H'), 'del_sq must be', id='zero del_sq'),
            pytest.param((1.0, 200.0, 1j, '1H'), 'B0 must be', id='complex field'),
            pytest.param((1.0, 200.0, 9.4, 1), 'isotope must be', id='numeric isotope'),
        ],
    )
    def test_a_bad_argument_is_refused(self, arguments, message):
        with pytest.raises(ValueError, match=message):
            r2csa2tauc(*arguments)
