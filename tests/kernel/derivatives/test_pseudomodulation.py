"""Tests for kernel/derivatives/pseudomodulation.py, the Hyde pseudomodulation of a field-swept spectrum.

Target: src/spintropy/kernel/derivatives/pseudomodulation.py

The single-precision reference values were measured in MATLAB R2025b. MATLAB
computes them in single, and pseudomodulation in double, so they agree to the
single-precision noise and no further.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy import pseudomodulation

SAMPLED = [0, 25, 45, 50, 55, 75, 100]

# fmt: off
MATLAB_DOUBLE_SPECTRUM = {
    0: [-2.8746995894834981e-08, -2.1457850607475848e-08, 0.36970716714859009, 0.9950186014175415,
        0.36970847845077515, -1.8055406059147572e-09, -2.1259092264358515e-08],
    1: [8.2620296382174274e-08, -1.0622609636357083e-07, 0.073390461504459381, -4.874597721027385e-07,
        -0.073392577469348907, 1.3927422060078243e-07, -7.9766905969336221e-08],
    2: [-7.9504805516883437e-11, 3.8190109408198225e-10, -0.0018240660429000854, 0.0049751708284020424,
        -0.0018236924661323428, 1.1575082004000592e-09, -2.9810812152142319e-10],
}
# fmt: on


def _gaussian(field):
    return np.exp(-(((np.asarray(field, dtype=float) - 0.35) / 0.005) ** 2))


class TestASinglePrecisionAxis:
    """`eps(max([1; abs(field)]))` is single's spacing for a single axis, so the check is at single's precision."""

    @staticmethod
    def _axis():
        return np.float32(0.3 + np.arange(101) * 0.001)

    def test_the_residual_the_tolerance_must_admit_is_there(self):
        """The premise: single's rounding leaves a residual far above double's tolerance and below single's."""
        field = self._axis()
        residual = np.max(np.abs(field - np.linspace(field[0], field[-1], 101)))
        assert 101 * np.spacing(1.0) < residual < 101 * np.spacing(np.float32(1))

    @pytest.mark.parametrize('mod_order', [0, 1, 2])
    def test_it_is_accepted_and_gives_matlabs_harmonic(self, mod_order):
        field = self._axis()
        output = pseudomodulation(field, _gaussian(field), 0.001, mod_order)
        np.testing.assert_allclose(output[SAMPLED], MATLAB_DOUBLE_SPECTRUM[mod_order], rtol=0, atol=1e-6)

    def test_a_single_precision_spectrum_is_accepted(self):
        field = self._axis()
        output = pseudomodulation(field, _gaussian(field).astype(np.float32), 0.001, 0)
        assert output[50] == pytest.approx(0.9950186, abs=1e-6)

    def test_an_axis_from_linspace_is_accepted(self):
        field = np.linspace(0.3, 0.4, 101, dtype=np.float32)
        output = pseudomodulation(field, _gaussian(field), 0.001, 1)
        assert np.max(np.abs(output)) == pytest.approx(0.084006942808628082, abs=1e-6)

    def test_an_axis_that_is_not_uniform_in_single_is_still_refused(self):
        field = self._axis()
        field[50] = field[50] + 1e-3
        with pytest.raises(ValueError, match='uniformly spaced'):
            pseudomodulation(field, _gaussian(field), 0.001, 1)


class TestADoublePrecisionAxis:
    def test_its_tolerance_stays_at_doubles_spacing(self):
        """A step of 1e-13 is above `101*eps(1)` and well under single's tolerance, so a double axis is refused."""
        field = np.linspace(0.3, 0.4, 101)
        field[50] = field[50] + 1e-13
        with pytest.raises(ValueError, match='uniformly spaced'):
            pseudomodulation(field, _gaussian(field), 0.001, 1)

    def test_a_field_above_one_scales_the_tolerance(self):
        field = np.linspace(300.0, 400.0, 101)
        spectrum = np.exp(-(((field - 350.0) / 5.0) ** 2))
        assert pseudomodulation(field, spectrum, 0.0, 0) == pytest.approx(spectrum, abs=1e-12)

    def test_zero_amplitude_returns_the_spectrum(self):
        field = np.linspace(0.3, 0.4, 101)
        np.testing.assert_allclose(
            pseudomodulation(field, _gaussian(field), 0.0, 0), _gaussian(field), rtol=0, atol=1e-12
        )

    @pytest.mark.parametrize('mod_order', [1, 2])
    def test_zero_amplitude_empties_the_harmonics(self, mod_order):
        field = np.linspace(0.3, 0.4, 101)
        np.testing.assert_array_equal(pseudomodulation(field, _gaussian(field), 0.0, mod_order), np.zeros(101))

    def test_small_amplitude_first_harmonic_is_the_derivative(self):
        """`J_1(x)` tends to `x/2`, so the first harmonic tends to `mod_amp/2` times the field derivative."""
        field = np.linspace(0.3, 0.4, 401)
        spectrum = _gaussian(field)
        output = pseudomodulation(field, spectrum, 1e-5, 1)
        derivative = -2 * (field - 0.35) / 0.005**2 * spectrum
        np.testing.assert_allclose(output, (1e-5 / 2) * derivative, rtol=0, atol=1e-6)


class TestTheGrumble:
    @pytest.mark.parametrize(
        'field, message',
        [
            pytest.param(np.arange(32), 'floating-point', id='integer axis'),
            pytest.param(np.linspace(0.3, 0.4, 32) + 0j, 'finite real', id='complex axis'),
            pytest.param(np.array([0.3, 0.4]), 'at least three', id='two points'),
            pytest.param(np.full(32, 0.3), 'sweep width', id='flat axis'),
            pytest.param(np.linspace(0.3, 0.4, 32) ** 2, 'uniformly spaced', id='uneven axis'),
        ],
    )
    def test_a_bad_axis_is_refused(self, field, message):
        with pytest.raises(ValueError, match=message):
            pseudomodulation(field, np.ones(field.size), 0.001, 1)
