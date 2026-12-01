"""Tests for interfaces/gaussian/brokensymm.py, the Yamaguchi estimate of an exchange coupling.

Target: src/spintropy/interfaces/gaussian/brokensymm.py

The infinite and NaN answers were measured in MATLAB R2025b.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spintropy import brokensymm

HARTREE_TO_HZ = 6.57968974479e15


def _props(energy, s_sq):
    return {'energy': energy, 's_sq': s_sq}


class TestEqualSpinSquaredValues:
    """`brokensymm.m` divides without a guard, so a zero denominator gives IEEE's answer and no error."""

    @pytest.mark.parametrize(
        'energy_sing, energy_trip, expected',
        [
            pytest.param(-100.0, -99.9, np.inf, id='triplet above the singlet'),
            pytest.param(-99.9, -100.0, -np.inf, id='triplet below the singlet'),
        ],
    )
    def test_a_nonzero_energy_gap_gives_a_signed_infinity(self, energy_sing, energy_trip, expected):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            J = brokensymm(_props(energy_sing, 1.0), _props(energy_trip, 1.0))
        assert J == expected

    def test_a_zero_energy_gap_gives_nan(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            J = brokensymm(_props(-100.0, 1.0), _props(-100.0, 1.0))
        assert np.isnan(J)


class TestUnequalSpinSquaredValues:
    """Every input that worked before the zero gap was handled gives exactly what it gave."""

    def test_the_value_is_the_equation_in_python_floats(self):
        energy_sing, energy_trip, s_sq_sing, s_sq_trip = -2310.123456789, -2310.123987654, 1.0123, 2.0345
        J = brokensymm(_props(energy_sing, s_sq_sing), _props(energy_trip, s_sq_trip))
        assert J == HARTREE_TO_HZ * ((energy_trip - energy_sing) / (s_sq_sing - s_sq_trip))

    def test_python_floats_give_a_python_float(self):
        J = brokensymm(_props(-100.0, 1.0), _props(-99.9, 2.0))
        assert type(J) is float

    def test_the_sign_follows_the_notation_of_the_equation(self):
        """The triplet above the singlet, with the larger <S^2>, is an antiferromagnetic J < 0."""
        assert brokensymm(_props(-100.0, 1.0), _props(-99.9, 2.0)) < 0


class TestTheGrumble:
    @pytest.mark.parametrize(
        'props_sing, props_trip, message',
        [
            pytest.param({'s_sq': 1.0}, _props(-1.0, 2.0), 'props_sing', id='singlet energy'),
            pytest.param(_props(-1.0, 2.0), {'s_sq': 1.0}, 'props_trip', id='triplet energy'),
            pytest.param({'energy': -1.0}, _props(-1.0, 2.0), 'props_sing', id='singlet s_sq'),
            pytest.param(_props(-1.0, 2.0), {'energy': -1.0}, 'props_trip', id='triplet s_sq'),
        ],
    )
    def test_a_missing_field_is_refused(self, props_sing, props_trip, message):
        with pytest.raises(ValueError, match=message):
            brokensymm(props_sing, props_trip)
