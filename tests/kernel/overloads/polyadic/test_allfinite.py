"""Tests for kernel/overloads/polyadic/allfinite.py.

Target: src/spintropy/kernel/overloads/polyadic/allfinite.py

`@polyadic/allfinite.m` calls `allfinite` on every core, prefix and suffix, and
on an opium that dispatches to the class's own method. MATLAB R2025b, one probe:

    allfinite(polyadic({{opium(2,1),eye(3)}}))             -> 1
    allfinite(polyadic({{opium(2,Inf),eye(3)}}))           -> 0
    allfinite(polyadic({{opium(2,NaN),eye(3)}}))           -> 0
    allfinite(prefix(opium(2,Inf),polyadic({{[1 2;3 4]}}))) -> 0
    allfinite(suffix(polyadic({{[1 2;3 4]}}),opium(2,Inf))) -> 0
    allfinite(prefix(opium(2,3),polyadic({{[1 2;3 4]}})))   -> 1

An `Opium` sent to `np.isfinite` would raise TypeError.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import Opium, Polyadic
from spintropy.kernel.overloads.polyadic.allfinite import allfinite
from spintropy.kernel.overloads.polyadic.prefix import prefix
from spintropy.kernel.overloads.polyadic.suffix import suffix

MATRIX = np.array([[1.0, 2.0], [3.0, 4.0]])


@pytest.mark.parametrize('coeff, expected', [(1, True), (2.5j, True), (np.inf, False), (np.nan, False)])
def test_an_opium_core_answers_for_its_coefficient(coeff, expected):
    """A core is asked through the opium's own method."""

    assert allfinite(Polyadic([[Opium(2, coeff), np.eye(3)]])) is expected


@pytest.mark.parametrize('coeff, expected', [(3, True), (np.inf, False)])
def test_an_opium_prefix_answers_for_its_coefficient(coeff, expected):
    """So is a prefix, which `simplify` would absorb and `prefix` does not."""

    assert allfinite(prefix(Opium(2, coeff), Polyadic([[MATRIX]]))) is expected


@pytest.mark.parametrize('coeff, expected', [(3, True), (np.inf, False)])
def test_an_opium_suffix_answers_for_its_coefficient(coeff, expected):
    """So is a suffix."""

    assert allfinite(suffix(Polyadic([[MATRIX]]), Opium(2, coeff))) is expected


def test_a_core_after_a_finite_opium_is_still_read():
    """The opium arm returns its answer for that element, not for the polyadic."""

    assert not allfinite(Polyadic([[Opium(2, 1), np.array([[np.inf]])]]))


def test_a_polyadic_without_an_opium_is_what_it_was():
    """Working inputs: dense and sparse cores, a nested polyadic, and a non-finite entry in each."""

    assert allfinite(Polyadic([[MATRIX, np.eye(3)]]))
    assert allfinite(Polyadic([[sps.eye(2, format='csr'), MATRIX]]))
    assert allfinite(Polyadic([[Polyadic([[MATRIX]]), MATRIX]]))

    bad = np.array([[1.0, np.nan], [0.0, 1.0]])
    assert not allfinite(Polyadic([[bad, MATRIX]]))
    assert not allfinite(Polyadic([[sps.csr_matrix(bad), MATRIX]]))
    assert not allfinite(Polyadic([[Polyadic([[bad]]), MATRIX]]))


A23 = np.array([[1 + 2j, 2 - 1j, 3], [4, 5j, 6 - 2j]])


def _implicit(matrix=A23):
    """An implicit core description that applies a matrix."""
    return {'action': lambda x: matrix @ x, 'adjoint': lambda x: matrix.conj().T @ x, 'dims': list(matrix.shape)}


def test_an_implicit_core_is_skipped():
    """`allfinite(small)` is true in MATLAB: an action has no values to read."""
    assert allfinite(Polyadic([[_implicit()]])) is True


def test_an_action_that_returns_infinities_is_still_skipped():
    """The action is never called."""
    calls = []

    def action(x):
        calls.append(x)
        return np.full((2, x.shape[1]), np.inf)

    assert allfinite(Polyadic([[{'action': action, 'adjoint': action, 'dims': [2, 3]}]])) is True
    assert calls == []


def test_a_matrix_beside_an_implicit_core_is_still_read():
    """A non-finite matrix core after the implicit one is found."""
    assert allfinite(Polyadic([[_implicit(), np.array([[1.0, np.nan], [0.0, 1.0]])]])) is False


def test_an_infinite_scalar_prefix_is_found():
    """`allfinite(prefix(Inf,small))` is false in MATLAB: the prefix is an opium, which answers for its coefficient."""
    from spintropy.kernel.overloads.polyadic.prefix import prefix

    assert allfinite(prefix(np.inf, Polyadic([[_implicit()]]))) is False
