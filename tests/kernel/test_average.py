"""Omega-guard parity test for kernel/average.py.

`average.m`'s omega guard has five clauses::

    if (~isnumeric(omega))||(~isreal(omega))||(~isscalar(omega))||...
       (~isfinite(omega))||(omega==0)
        error('omega parameter must be a non-zero finite real number.');

In MATLAB ``isnumeric(true)`` is **false**, so a logical is refused; in
Python ``bool`` is a subclass of ``int``, so ``np.isscalar(True)``,
``np.isreal(True)`` and ``np.isfinite(True)`` are all true and ``True != 0``,
and without an explicit ``bool`` exclusion a logical would be accepted where
the ``.m`` errors. These tests pin the exclusion.

Coverage: SCOPE31-PARTIAL — this pins the omega guard described above. It is
not full coverage of src/spintropy/kernel/average.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from spintropy.kernel.average import _grumble

H = np.zeros((2, 2))

OMEGA_MESSAGE = 'omega parameter must be a non-zero finite real number.'


@pytest.mark.parametrize(
    'omega',
    [True, np.True_],
    ids=['python-bool', 'numpy-bool'],
)
def test_a_logical_omega_is_rejected(omega):
    """MATLAB `isnumeric(true)` is false, so the `.m` errors on a logical."""
    with pytest.raises(ValueError, match=OMEGA_MESSAGE):
        _grumble(H, H, H, omega, 'kernel')


@pytest.mark.parametrize(
    'omega',
    [0, 0.0, np.float64(0.0), np.inf, -np.inf, np.nan],
    ids=['int-zero', 'float-zero', 'numpy-zero', 'inf', '-inf', 'nan'],
)
def test_zero_and_non_finite_omega_are_rejected(omega):
    """The guard's `~isfinite(omega)` and `omega==0` clauses refuse a zero and a non-finite omega."""
    with pytest.raises(ValueError, match=OMEGA_MESSAGE):
        _grumble(H, H, H, omega, 'kernel')


@pytest.mark.parametrize(
    'omega',
    [1.0, 2, -3.5, np.float64(2.0), np.int64(3), 2 * np.pi * 1000],
    ids=['float', 'int', 'negative', 'numpy-float', 'numpy-int', 'a-real-call'],
)
def test_a_non_zero_finite_real_scalar_is_accepted(omega):
    """Every omega the tree actually passes must survive the guard."""
    _grumble(H, H, H, omega, 'kernel')


@pytest.mark.parametrize(
    'omega',
    ['abc', None, 1 + 2j, np.array([2.0]), np.array(2.0)],
    ids=['str', 'none', 'complex', 'array', 'zero-d-array'],
)
def test_non_real_non_scalar_omega_is_rejected_without_a_type_error(omega):
    """Clause order is load-bearing: `and` must short-circuit before `np.isfinite`."""
    with pytest.raises(ValueError, match=OMEGA_MESSAGE):
        _grumble(H, H, H, omega, 'kernel')
