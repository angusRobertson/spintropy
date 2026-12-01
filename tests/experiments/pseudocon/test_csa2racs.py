"""Tests for experiments/pseudocon/csa2racs.py: the residual anisotropic chemical shift and its scalar checks.

Target: src/spintropy/experiments/pseudocon/csa2racs.py

Two kinds of claim are pinned:

- **The value.** For a symmetric traceless shift tensor and susceptibility tensor
  the second-rank parts are the tensors themselves, so the answer is
  `1e-30 * B^2 / (15 mu_0 k_B T) * trace(csa chi)`, written out here from the
  constants, independently of the code under test.
- **The scalar checks.** The `.m` accepts a field and a temperature of any
  numeric class, as a size-one array, because a MATLAB scalar is a 1x1 array of
  any class. A numpy integer, a single-precision value, a 0-d array and a
  one-element array therefore give the Python number's exact bytes. A bool, a
  vector, a complex value and a non-positive temperature are refused with the
  `.m`'s messages.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

from spintropy import csa2racs

# Symmetric traceless tensors, so that each is its own second-rank part
CSA_TENSOR = np.array([[10.0, 3.0, 1.0], [3.0, -4.0, 2.0], [1.0, 2.0, -6.0]])
CHI_TENSOR = np.array([[5.0, 1.0, 0.5], [1.0, -2.0, 0.25], [0.5, 0.25, -3.0]])

# The refusal messages of the .m
B_MESSAGE = 'B must be a real scalar.'
T_MESSAGE = 'T must be a positive real scalar.'


def test_the_answer_is_the_field_and_temperature_factor_times_the_trace() -> None:
    """`racs = 1e-30 * B^2 / (15 mu_0 k_B T) * trace(csa chi)` for symmetric traceless tensors."""

    mu_0 = 4 * np.pi * 1e-7
    k_b = 1.38064852e-23
    expected = 1e-30 * (14.1**2 / (15 * mu_0 * k_b * 298.0)) * np.trace(CSA_TENSOR @ CHI_TENSOR)
    assert np.isclose(csa2racs(CSA_TENSOR, CHI_TENSOR, 14.1, 298.0), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    'wrap',
    [np.float64, np.array, lambda value: np.array([value]), lambda value: np.array([[value]])],
    ids=['np.float64', '0-d array', '(1,) array', '(1, 1) array'],
)
@pytest.mark.parametrize('scalar_name', ['B', 'T'])
def test_a_numpy_float_or_size_one_array_gives_the_python_floats_bytes(wrap: Any, scalar_name: str) -> None:
    """The reduction of a size-one argument to a scalar changes no byte of the answer."""

    reference = csa2racs(CSA_TENSOR, CHI_TENSOR, 14.1, 298.0)
    if scalar_name == 'B':
        wrapped = csa2racs(CSA_TENSOR, CHI_TENSOR, wrap(14.1), 298.0)
    else:
        wrapped = csa2racs(CSA_TENSOR, CHI_TENSOR, 14.1, wrap(298.0))
    assert np.float64(wrapped).tobytes() == np.float64(reference).tobytes()


def test_numpy_integers_are_a_field_and_a_temperature() -> None:
    """`csa2racs(csa, chi, int64(14), int64(298))` passes the .m's checks, and numpy integers pass here."""

    wrapped = csa2racs(CSA_TENSOR, CHI_TENSOR, np.int64(14), np.int64(298))
    reference = csa2racs(CSA_TENSOR, CHI_TENSOR, 14, 298)
    assert np.float64(wrapped).tobytes() == np.float64(reference).tobytes()


def test_a_single_precision_field_and_temperature_are_accepted() -> None:
    """`single(14.1)` and `single(298)` pass the .m's checks, and so do their `np.float32` values."""

    wrapped = csa2racs(CSA_TENSOR, CHI_TENSOR, np.float32(14.1), np.float32(298.0))
    reference = csa2racs(CSA_TENSOR, CHI_TENSOR, float(np.float32(14.1)), 298.0)
    assert np.float64(wrapped).tobytes() == np.float64(reference).tobytes()


@pytest.mark.parametrize(
    'field',
    [
        pytest.param(True, id='bool'),
        pytest.param(np.array([14.1, 14.2]), id='two elements'),
        pytest.param(np.array([]), id='empty'),
        pytest.param(14.1 + 0j, id='complex'),
        pytest.param('14.1', id='string'),
    ],
)
def test_a_field_that_is_not_a_numeric_real_scalar_is_refused(field: Any) -> None:
    """The `.m` refuses each of these on `isnumeric`, `isreal` or `isscalar`, with one message."""

    with pytest.raises(ValueError, match='^' + re.escape(B_MESSAGE) + '$'):
        csa2racs(CSA_TENSOR, CHI_TENSOR, field, 298.0)


@pytest.mark.parametrize(
    'temperature',
    [
        pytest.param(True, id='bool'),
        pytest.param(np.array([298.0, 300.0]), id='two elements'),
        pytest.param(298.0 + 0j, id='complex'),
        pytest.param('298', id='string'),
        pytest.param(0.0, id='zero'),
        pytest.param(np.int64(-5), id='negative numpy integer'),
    ],
)
def test_a_temperature_that_is_not_a_positive_numeric_real_scalar_is_refused(temperature: Any) -> None:
    """The `.m` refuses each of these on `isnumeric`, `isreal`, `isscalar` or `T<=0`, with one message."""

    with pytest.raises(ValueError, match='^' + re.escape(T_MESSAGE) + '$'):
        csa2racs(CSA_TENSOR, CHI_TENSOR, 14.1, temperature)


# Four ways to hold one MATLAB scalar, each a 1x1 array there
SCALAR_HOLDERS = {
    '0-d': np.array,
    '(1,)': lambda value: np.array([value]),
    '(1, 1)': lambda value: np.array([[value]]),
    '(1, 1, 1)': lambda value: np.full((1, 1, 1), value),
}


@pytest.mark.parametrize('holder', SCALAR_HOLDERS.values(), ids=SCALAR_HOLDERS.keys())
def test_the_racs_goes_as_b_squared_over_t_however_they_are_held(holder: Any) -> None:
    """The .m's prefactor is B^2/(15 mu_0 k_b T), so doubling B quadruples the RACS and halving T doubles it."""

    reference = csa2racs(CSA_TENSOR, CHI_TENSOR, 1.0, 298.0)
    assert reference != 0.0
    doubled_field = csa2racs(CSA_TENSOR, CHI_TENSOR, holder(2.0), 298.0)
    halved_temperature = csa2racs(CSA_TENSOR, CHI_TENSOR, 1.0, holder(149.0))
    assert isinstance(doubled_field, float)
    assert isinstance(halved_temperature, float)
    np.testing.assert_allclose(doubled_field, 4.0 * reference, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(halved_temperature, 2.0 * reference, rtol=1e-14, atol=0.0)


def test_a_single_precision_field_is_its_own_value_as_a_double() -> None:
    """np.float32(14.1) gives the RACS of the double that holds the same value."""

    field = np.float32(14.1)
    answer = csa2racs(CSA_TENSOR, CHI_TENSOR, field, 298.0)
    assert answer == csa2racs(CSA_TENSOR, CHI_TENSOR, float(field), 298.0)
