"""Tests for kernel/line_shapes/lorentzfun.py: the phased Lorentzian and its scalar checks.

Target: src/spintropy/kernel/line_shapes/lorentzfun.py

Two kinds of claim are pinned:

- **The value.** With `gam = fwhm/2` the absorption mode at the peak is
  `ampl/(2*pi*gam)` and falls to half at `x = offs + gam`, and a phase `phi`
  mixes absorption and dispersion as a rotation, so that
  `real_part + 1j*imag_part` is the unphased line times `exp(1j*phi)`. Each
  holds whatever the code under test does.
- **The scalar checks.** The `.m` accepts `fwhm`, `offs`, `ampl` and `phi` of any
  numeric class with `numel==1`, so a numpy scalar, a 0-d array and a
  one-element array are scalars, and each gives the Python number's exact
  bytes. A bool, a vector, a complex value, a string and a non-positive width
  are refused with the `.m`'s messages.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

from spintropy import lorentzfun

# The refusal messages of the .m
MESSAGES = {
    'fwhm': 'fwhm must be a positive real scalar.',
    'offs': 'offs must be a real scalar.',
    'ampl': 'ampl must be a real scalar.',
    'phi': 'phi must be a real scalar.',
}

# One call every parameter of which is valid
X_GRID = np.array([0.0, 1.0])
VALID = {'offs': 0.0, 'ampl': 1.0, 'fwhm': 2.0, 'phi': 0.0}


def call(**overrides: Any) -> tuple[np.ndarray, np.ndarray]:
    """`lorentzfun` on the valid call with some parameters replaced."""

    values = {**VALID, **overrides}
    return lorentzfun(values['offs'], values['ampl'], values['fwhm'], X_GRID, values['phi'])


def test_the_peak_is_ampl_over_two_pi_gam_and_halves_at_one_gam() -> None:
    """With `fwhm=2` (`gam=1`) the unphased line is `1/(2*pi)` at the peak and half that at `x=1`."""

    real_part, imag_part = call()
    assert np.isclose(real_part[0], 1 / (2 * np.pi), rtol=1e-14, atol=0)
    assert np.isclose(real_part[1], real_part[0] / 2, rtol=1e-14, atol=0)
    assert imag_part[0] == 0.0
    assert np.isclose(imag_part[1], real_part[0] / 2, rtol=1e-14, atol=0)


def test_the_phase_rotates_absorption_and_dispersion() -> None:
    """`real + 1j*imag` at phase `phi` is the unphased line times `exp(1j*phi)`."""

    unphased = np.array(call()[0]) + 1j * np.array(call()[1])
    real_part, imag_part = call(phi=0.7)
    assert np.allclose(real_part + 1j * imag_part, unphased * np.exp(1j * 0.7), rtol=1e-13, atol=1e-16)


@pytest.mark.parametrize('parameter', ['offs', 'ampl', 'fwhm', 'phi'])
@pytest.mark.parametrize(
    'wrap',
    [np.float64, np.array, lambda value: np.array([value]), lambda value: np.array([[value]])],
    ids=['np.float64', '0-d array', '(1,) array', '(1, 1) array'],
)
def test_a_numpy_scalar_or_size_one_array_parameter_gives_the_python_floats_bytes(parameter: str, wrap: Any) -> None:
    """The reduction of a size-one parameter to a scalar changes no byte of either output."""

    value = VALID[parameter]
    reference = call(**{parameter: value})
    wrapped = call(**{parameter: wrap(value)})
    assert wrapped[0].tobytes() == reference[0].tobytes()
    assert wrapped[1].tobytes() == reference[1].tobytes()
    assert wrapped[0].shape == X_GRID.shape


def test_the_row_failing_input_gives_the_analytic_values() -> None:
    """`lorentzfun(0.0, 1.0, np.array(2.0), np.array([0.0, 1.0]), 0.0)` is `[1, 1/2]/(2*pi)` and `[0, 1/2]/(2*pi)`."""

    real_part, imag_part = lorentzfun(0.0, 1.0, np.array(2.0), np.array([0.0, 1.0]), 0.0)
    assert np.allclose(real_part, np.array([1.0, 0.5]) / (2 * np.pi), rtol=1e-14, atol=0)
    assert np.allclose(imag_part, np.array([0.0, 0.5]) / (2 * np.pi), rtol=1e-14, atol=0)


def test_numpy_integers_are_parameters() -> None:
    """An integer width, amplitude, offset and phase pass the `.m`'s checks and give the Python integers' bytes."""

    wrapped = lorentzfun(np.int64(0), np.int64(1), np.int64(2), X_GRID, np.int64(0))
    reference = lorentzfun(0, 1, 2, X_GRID, 0)
    assert wrapped[0].tobytes() == reference[0].tobytes()
    assert wrapped[1].tobytes() == reference[1].tobytes()


BAD_SCALARS = [
    pytest.param(True, id='bool'),
    pytest.param(np.array([1.0, 2.0]), id='two elements'),
    pytest.param(np.array([]), id='empty'),
    pytest.param(1.0 + 0j, id='complex'),
    pytest.param('1', id='string'),
]


@pytest.mark.parametrize('parameter', ['offs', 'ampl', 'fwhm', 'phi'])
@pytest.mark.parametrize('bad', BAD_SCALARS)
def test_a_parameter_that_is_not_a_numeric_real_scalar_is_refused(parameter: str, bad: Any) -> None:
    """The `.m` refuses each of these on `isnumeric`, `isreal` or `numel`, with that parameter's message."""

    with pytest.raises(ValueError, match='^' + re.escape(MESSAGES[parameter]) + '$'):
        call(**{parameter: bad})


@pytest.mark.parametrize('fwhm', [0.0, -1.0, np.int64(0)])
def test_a_width_that_is_not_positive_is_refused(fwhm: Any) -> None:
    """The `.m`'s `fwhm<=0`."""

    with pytest.raises(ValueError, match='^' + re.escape(MESSAGES['fwhm']) + '$'):
        call(fwhm=fwhm)


def test_an_x_that_is_not_a_real_numeric_array_is_refused() -> None:
    """The `.m`'s first clause, with its message."""

    with pytest.raises(ValueError, match='^x must be an array of real numbers[.]$'):
        lorentzfun(0.0, 1.0, 2.0, np.array([0.0, 1j]), 0.0)


# Four ways to hold one MATLAB scalar, each a 1x1 array there
SCALAR_HOLDERS = {
    '0-d': np.array,
    '(1,)': lambda value: np.array([value]),
    '(1, 1)': lambda value: np.array([[value]]),
    '(1, 1, 1)': lambda value: np.full((1, 1, 1), value),
}


@pytest.mark.parametrize('holder', SCALAR_HOLDERS.values(), ids=SCALAR_HOLDERS.keys())
def test_the_phased_lorentzian_takes_its_hand_values_however_the_parameters_are_held(holder: Any) -> None:
    """With offs=1, ampl=2, fwhm=2 the .m gives A=ampl/(2 pi gam)=1/pi and, one width off, A/2 in each part."""

    amplitude = 1.0 / np.pi
    x = np.array([1.0, 2.0])

    # At zero phase the real part is the absorption and the imaginary part the dispersion
    real_part, imag_part = lorentzfun(holder(1.0), holder(2.0), holder(2.0), x, holder(0.0))
    assert real_part.shape == (2,)
    assert imag_part.shape == (2,)
    np.testing.assert_allclose(real_part, [amplitude, amplitude / 2.0], rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(imag_part, [0.0, amplitude / 2.0], rtol=1e-14, atol=0.0)

    # A quarter turn of the phase takes the absorption into the imaginary part
    real_part, imag_part = lorentzfun(holder(1.0), holder(2.0), holder(2.0), x, holder(np.pi / 2.0))
    np.testing.assert_allclose(real_part, [0.0, -amplitude / 2.0], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(imag_part, [amplitude, amplitude / 2.0], rtol=0.0, atol=1e-15)
