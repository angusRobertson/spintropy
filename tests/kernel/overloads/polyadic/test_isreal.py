"""Tests for kernel/overloads/polyadic/isreal.py.

Target: src/spintropy/kernel/overloads/polyadic/isreal.py

`isreal.m` walks the cores, the prefixes and the suffixes and answers false at
the first element that is not real. An opium answers for its coefficient, and
an implicit core, whose values cannot be read, is never real. MATLAB R2025b,
with `R=polyadic({{[1 2;3 4]}})` and `small` a polyadic of one implicit core:

    isreal(prefix(2,R)), isreal(suffix(R,2))            ->  1 1
    isreal(prefix(2i,R)), isreal(suffix(R,2i))          ->  0 0
    isreal(polyadic({{[1 2;3 4],opium(2,1)}}))          ->  1
    isreal(polyadic({{[1 2;3 4],opium(2,1i)}}))         ->  0
    isreal(polyadic({{[1 2;3 4],opium(2,complex(2,0))}}))  ->  0
    isreal(small)                                       ->  0

Realness is a property of the stored type, in MATLAB and here: a complex
coefficient with a zero imaginary part is not real.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.isreal import isreal
from spintropy.kernel.overloads.polyadic.prefix import prefix
from spintropy.kernel.overloads.polyadic.suffix import suffix

REAL = np.array([[1.0, 2.0], [3.0, 4.0]])


def _real_action_core():
    """An implicit core whose action happens to be real."""
    return {'action': lambda x: REAL @ x, 'adjoint': lambda x: REAL.T @ x, 'dims': [2, 2]}


def test_real_cores_are_real():
    """Dense, sparse and integer cores."""
    assert isreal(Polyadic([[REAL, sps.eye(3, format='csr')], [np.ones((2, 2), dtype=int), np.ones((3, 3))]])) is True


@pytest.mark.parametrize('core', [REAL.astype(complex), sps.eye(2, format='csr', dtype=complex), REAL + 1j])
def test_a_complex_typed_core_is_not_real(core):
    """The stored type decides, whatever the imaginary parts hold."""
    assert isreal(Polyadic([[REAL, core]])) is False


def test_a_real_opium_core_is_real():
    """`isreal(polyadic({{[1 2;3 4],opium(2,1)}}))` is 1 in MATLAB: the opium answers for its coefficient."""
    assert isreal(Polyadic([[REAL, Opium(2, 1)]])) is True
    assert isreal(Polyadic([[REAL, Opium(2, 2.5)]])) is True


@pytest.mark.parametrize('coeff', [1j, complex(2, 0), np.complex128(3)])
def test_a_complex_opium_core_is_not_real(coeff):
    """`opium(2,1i)` and `opium(2,complex(2,0))` are both 0 in MATLAB."""
    assert isreal(Polyadic([[REAL, Opium(2, coeff)]])) is False


def test_a_real_scalar_affix_keeps_a_real_polyadic_real():
    """`isreal(prefix(2,R))` and `isreal(suffix(R,2))` are 1 in MATLAB: the affix is an opium of coefficient 2."""
    real_polyadic = Polyadic([[REAL]])

    assert isinstance(prefix(2, real_polyadic).prefix[0], Opium)
    assert isreal(prefix(2, real_polyadic)) is True
    assert isreal(suffix(real_polyadic, 2)) is True


def test_a_complex_scalar_affix_is_not_real():
    """`isreal(prefix(2i,R))` and `isreal(suffix(R,2i))` are 0 in MATLAB."""
    real_polyadic = Polyadic([[REAL]])

    assert isreal(prefix(2j, real_polyadic)) is False
    assert isreal(suffix(real_polyadic, 2j)) is False


def test_complex_matrix_affixes_are_not_real():
    """A complex prefix or suffix matrix beside real cores."""
    with_prefix = Polyadic([[REAL]])
    with_prefix.prefix = [REAL + 1j]
    with_suffix = Polyadic([[REAL]])
    with_suffix.suffix = [REAL.astype(complex)]

    assert isreal(with_prefix) is False
    assert isreal(with_suffix) is False


def test_an_implicit_core_is_never_real():
    """`isreal(small)` is 0 in MATLAB, though this action maps real blocks to real blocks."""
    assert isreal(Polyadic([[_real_action_core()]])) is False
    assert isreal(Polyadic([[REAL, _real_action_core()]])) is False


def test_nested_polyadics_answer_for_themselves():
    """A nested polyadic is walked in turn, as a core and as an affix."""
    assert isreal(Polyadic([[REAL, Polyadic([[REAL, Opium(2, 1)]])]])) is True
    assert isreal(Polyadic([[REAL, Polyadic([[REAL, Opium(2, 1j)]])]])) is False
    assert isreal(Polyadic([[REAL, Polyadic([[_real_action_core()]])]])) is False
    outer = Polyadic([[REAL]])
    outer.prefix = [Polyadic([[REAL + 1j]])]
    assert isreal(outer) is False
