"""Tests for kernel/line_shapes/gaussfun.py: the normalised Gaussian and its width check.

Target: src/spintropy/kernel/line_shapes/gaussfun.py

Two kinds of claim are pinned:

- **The value.** The Gaussian of full width at half maximum `fwhm` peaks at
  `1/(sigma*sqrt(2*pi))` with `sigma = fwhm/(2*sqrt(2*ln 2))`, falls to half of
  that peak at `x = fwhm/2`, and integrates to one. Each is an identity of the
  Gaussian that holds whatever the code under test does.
- **The width check.** The `.m` accepts a width of any numeric class with
  `numel==1`, so a numpy scalar, a 0-d array and a one-element array are
  widths, and each gives the Python float's exact bytes. A bool, a vector, a
  complex value, a string and a non-positive width are refused with the `.m`'s
  message.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

from spintropy import gaussfun

# The refusal messages of the .m
FWHM_MESSAGE = 'fwhm must be a positive real number.'
X_MESSAGE = 'x must be an array of real numbers.'


def test_the_peak_is_one_over_sigma_root_two_pi() -> None:
    """At `x = 0` the value is `1/(sigma*sqrt(2*pi))`."""

    sigma = 2.0 / (2 * np.sqrt(2 * np.log(2)))
    assert np.isclose(gaussfun(np.array([0.0]), 2.0)[0], 1 / (sigma * np.sqrt(2 * np.pi)), rtol=1e-14, atol=0)


def test_the_value_halves_at_half_the_full_width() -> None:
    """The value at `x = fwhm/2` is half the peak, which is what full width at half maximum means."""

    y = gaussfun(np.array([0.0, 1.0]), 2.0)
    assert np.isclose(y[1], y[0] / 2, rtol=1e-14, atol=0)


def test_the_area_is_one() -> None:
    """The normalised Gaussian integrates to one."""

    x = np.linspace(-20.0, 20.0, 200001)
    assert np.isclose(np.trapezoid(gaussfun(x, 2.0), x), 1.0, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    'wrap',
    [np.float64, np.int64, np.array, lambda value: np.array([value]), lambda value: np.array([[value]]), np.float32],
    ids=['np.float64', 'np.int64', '0-d array', '(1,) array', '(1, 1) array', 'np.float32'],
)
def test_a_numpy_scalar_or_size_one_array_width_gives_the_python_numbers_bytes(wrap: Any) -> None:
    """`gaussfun([0 1], 2)` is the same call with the width held in numpy, whatever its class, shape or rank."""

    x = np.array([0.0, 1.0])
    assert gaussfun(x, wrap(2)).tobytes() == gaussfun(x, 2).tobytes()
    assert gaussfun(x, wrap(2)).shape == x.shape


def test_a_size_one_array_width_does_not_change_the_shape_of_the_output() -> None:
    """A `(1, 1)` width must not broadcast a vector `x` into a matrix."""

    x = np.linspace(-1.0, 1.0, 5)
    assert gaussfun(x, np.array([[2.0]])).shape == (5,)


@pytest.mark.parametrize(
    'fwhm',
    [
        pytest.param(True, id='bool'),
        pytest.param(np.bool_(True), id='numpy bool'),
        pytest.param(np.array([1.0, 2.0]), id='two elements'),
        pytest.param(np.array([]), id='empty'),
        pytest.param(2.0 + 0j, id='complex'),
        pytest.param('2', id='string'),
        pytest.param(0.0, id='zero'),
        pytest.param(np.int64(-1), id='negative numpy integer'),
    ],
)
def test_a_width_that_is_not_a_positive_numeric_real_scalar_is_refused(fwhm: Any) -> None:
    """The `.m` refuses each of these on `isnumeric`, `isreal`, `numel` or `fwhm<=0`, with one message."""

    with pytest.raises(ValueError, match='^' + re.escape(FWHM_MESSAGE) + '$'):
        gaussfun(np.array([0.0, 1.0]), fwhm)


def test_an_x_that_is_not_a_real_numeric_array_is_refused() -> None:
    """The `.m`'s first clause, with its message."""

    with pytest.raises(ValueError, match='^' + re.escape(X_MESSAGE) + '$'):
        gaussfun(np.array([0.0, 1j]), 2.0)


# Four ways to hold one MATLAB scalar, each a 1x1 array there
SCALAR_HOLDERS = {
    '0-d': np.array,
    '(1,)': lambda value: np.array([value]),
    '(1, 1)': lambda value: np.array([[value]]),
    '(1, 1, 1)': lambda value: np.full((1, 1, 1), value),
}


@pytest.mark.parametrize('holder', SCALAR_HOLDERS.values(), ids=SCALAR_HOLDERS.keys())
def test_a_unit_area_gaussian_falls_to_half_its_peak_at_half_a_width_however_the_width_is_held(holder: Any) -> None:
    """The peak of a unit-area Gaussian is sqrt(4 ln 2 / pi) / fwhm, and half a width off the centre it halves."""

    peak = np.sqrt(4.0 * np.log(2.0) / np.pi) / 2.0
    values = gaussfun(np.array([0.0, 1.0]), holder(2.0))
    assert values.shape == (2,)
    np.testing.assert_allclose(values, [peak, peak / 2.0], rtol=1e-14, atol=0.0)
