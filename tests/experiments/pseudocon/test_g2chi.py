"""Tests for experiments/pseudocon/g2chi.py: the Curie-law susceptibility tensor and its scalar checks.

Target: src/spintropy/experiments/pseudocon/g2chi.py

Two kinds of claim are pinned:

- **The value.** The tensor is the Curie prefactor, `S(S+1) mu_0 mu_B^2 / (3 k_B T)`,
  times `1e30` and the Gram matrix `g g^T`, with the transpose on the right. The
  test writes that out from the constants, independently of the code under
  test, and checks it for a deliberately non-symmetric `g`, where `g g^T`
  and `g^T g` differ.
- **The scalar checks.** The `.m` accepts a temperature and a spin of any numeric
  class, as a size-one array, because a MATLAB scalar is a 1x1 array of any class.
  A numpy integer, a single-precision value, a 0-d array and a one-element array
  therefore give the Python number's exact bytes. A bool, a vector, a complex
  value, a bound and a spin that is not a half-integer are refused with the
  `.m`'s messages.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

from spintropy import g2chi

# A real, deliberately non-symmetric g-tensor, so that g g^T and g^T g differ
G_TENSOR = np.array([[2.00, 0.10, 0.00], [0.00, 2.10, 0.05], [0.02, 0.00, 2.20]])

# The refusal messages of the .m
T_MESSAGE = 'T must be a positive real scalar.'
S_MESSAGE = 'S must be a positive integer or half-integer number.'


def curie_prefactor(spin: float, temperature: float) -> float:
    """`S(S+1) mu_0 mu_B^2 / (3 k_B T)` from the CODATA-2014 constants the `.m` carries."""

    mu_b = 9.274009994e-24
    mu_0 = 4 * np.pi * 1e-7
    k_b = 1.38064852e-23
    return spin * (spin + 1) * mu_0 * mu_b**2 / (3 * k_b * temperature)


def test_the_tensor_is_the_curie_prefactor_times_the_gram_matrix_g_gt() -> None:
    """`chi = 1e30 * prefactor * g g^T`, symmetric, and not `g^T g`."""

    chi = g2chi(G_TENSOR, 298.0, 1.5)
    expected = 1e30 * curie_prefactor(1.5, 298.0) * (G_TENSOR @ G_TENSOR.T)
    assert np.allclose(chi, expected, rtol=1e-13, atol=0)
    assert np.allclose(chi, chi.T, rtol=1e-13, atol=0)
    assert not np.allclose(chi, 1e30 * curie_prefactor(1.5, 298.0) * (G_TENSOR.T @ G_TENSOR), rtol=1e-3, atol=0)


@pytest.mark.parametrize(
    'wrap', [np.float64, np.array, lambda value: np.array([value]), lambda value: np.array([[value]])]
)
@pytest.mark.parametrize('scalar_name', ['T', 'S'])
def test_a_numpy_float_or_size_one_array_gives_the_python_floats_bytes(wrap: Any, scalar_name: str) -> None:
    """The reduction of a size-one argument to a scalar changes no byte of the answer."""

    reference = g2chi(G_TENSOR, 298.0, 1.5)
    if scalar_name == 'T':
        wrapped = g2chi(G_TENSOR, wrap(298.0), 1.5)
    else:
        wrapped = g2chi(G_TENSOR, 298.0, wrap(1.5))
    assert wrapped.tobytes() == reference.tobytes()


def test_numpy_integers_are_a_temperature_and_a_spin() -> None:
    """`g2chi(g, T, S)` with `T` from an integer array is what MATLAB computes, and it runs here too."""

    temperatures = np.array([250, 298, 350])
    for temperature, python_temperature in zip(temperatures, [250, 298, 350]):
        chi = g2chi(np.diag([2.0, 2.0, 2.2]), temperature, 0.5)
        assert chi.tobytes() == g2chi(np.diag([2.0, 2.0, 2.2]), python_temperature, 0.5).tobytes()
    spin_one = g2chi(G_TENSOR, 298.0, np.int64(1))
    assert spin_one.tobytes() == g2chi(G_TENSOR, 298.0, 1).tobytes()


def test_a_single_precision_temperature_and_spin_are_accepted() -> None:
    """`single(298)` and `single(1.5)` pass the .m's checks, and give the double-precision answer for those values."""

    chi = g2chi(G_TENSOR, np.float32(298.0), np.float32(1.5))
    assert chi.tobytes() == g2chi(G_TENSOR, 298.0, 1.5).tobytes()


@pytest.mark.parametrize(
    'temperature',
    [
        pytest.param(True, id='bool'),
        pytest.param(np.array([298.0, 300.0]), id='two elements'),
        pytest.param(np.array([]), id='empty'),
        pytest.param(298.0 + 0j, id='complex'),
        pytest.param('298', id='string'),
        pytest.param(0.0, id='zero'),
        pytest.param(np.int64(-5), id='negative numpy integer'),
    ],
)
def test_a_temperature_that_is_not_a_positive_numeric_real_scalar_is_refused(temperature: Any) -> None:
    """The `.m` refuses each of these on `isnumeric`, `isreal`, `isscalar` or `T<=0`, with one message."""

    with pytest.raises(ValueError, match='^' + re.escape(T_MESSAGE) + '$'):
        g2chi(G_TENSOR, temperature, 0.5)


@pytest.mark.parametrize(
    'spin',
    [
        pytest.param(True, id='bool'),
        pytest.param(np.array([0.5, 1.0]), id='two elements'),
        pytest.param(0.5 + 0j, id='complex'),
        pytest.param('0.5', id='string'),
        pytest.param(0, id='zero'),
        pytest.param(0.3, id='not a half-integer'),
        pytest.param(np.float32(0.3), id='single not a half-integer'),
    ],
)
def test_a_spin_that_is_not_a_positive_half_integer_scalar_is_refused(spin: Any) -> None:
    """The `.m` refuses each of these on `isnumeric`, `isreal`, `isscalar`, `S<=0` or `mod(2*S,1)`."""

    with pytest.raises(ValueError, match='^' + re.escape(S_MESSAGE) + '$'):
        g2chi(G_TENSOR, 298.0, spin)


# Four ways to hold one MATLAB scalar, each a 1x1 array there
SCALAR_HOLDERS = {
    '0-d': np.array,
    '(1,)': lambda value: np.array([value]),
    '(1, 1)': lambda value: np.array([[value]]),
    '(1, 1, 1)': lambda value: np.full((1, 1, 1), value),
}


@pytest.mark.parametrize('temperature', np.array([250, 298, 350]))
def test_the_curie_law_holds_over_the_elements_of_an_integer_temperature_array(temperature: Any) -> None:
    """The failing loop: each element is an np.int64 temperature, and chi times the temperature is a constant."""

    reference = g2chi(G_TENSOR, 100.0, 0.5) * 100.0
    assert np.all(reference[np.nonzero(reference)] != 0.0)
    np.testing.assert_allclose(g2chi(G_TENSOR, temperature, 0.5) * float(temperature), reference, rtol=1e-14, atol=0.0)


@pytest.mark.parametrize('holder', SCALAR_HOLDERS.values(), ids=SCALAR_HOLDERS.keys())
def test_chi_scales_by_s_times_s_plus_one_however_the_temperature_and_spin_are_held(holder: Any) -> None:
    """S=1 against S=1/2 is 2/(3/4)=8/3, and a size-one holder must leave a 3x3 tensor."""

    half = g2chi(G_TENSOR, holder(298.0), holder(0.5))
    whole = g2chi(G_TENSOR, holder(298.0), holder(1))
    assert half.shape == (3, 3)
    assert whole.shape == (3, 3)
    np.testing.assert_allclose(whole, half * 8.0 / 3.0, rtol=1e-14, atol=0.0)
