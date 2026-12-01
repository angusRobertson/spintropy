"""Tests for kernel/coherence.py. SCOPE31-PARTIAL.

coherence.m indexes M(:,spins) with a vector of doubles, of either
orientation, or with a scalar, which in MATLAB is a 1x1 vector. coherence's
_grumble accepts the same values, and the body must read each of them as the
list of spin numbers it holds rather than use the raw object as a numpy index.

Ground truth, measured with coherence.m on R2025b, on the 1H-13C
pair and the state built below (spin numbers counted from one there):

    {{[1 2],1}}, {{[1;2],1}}     keep L+(1H) and L+(13C), coefficients -4/sqrt(2)
                                 and -5/sqrt(2) in the sphten-liouv basis
    {{2,1}}                      keeps L+(13C) only
    {{zeros(1,0),0}}             no spin selected, so order 0 holds everywhere and
                                 the whole state survives
    {{[1 2;1 2],1}}, {{[],1}}    refused: 'spin numbers in spec must be a vector
    {{reshape([1 2],1,1,2),1}}   of positive integers within the system bounds.'
    {{1.5,1}}                    refused with the same message

This file pins the spin number specification. It does not cover the function's
whole contract (stacks, Fokker-Planck folding, sparse input), so it is PARTIAL.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import coherence, state
from spintropy.tests.lib.test_spin_system import test_spin_system

_FORMALISMS = ['sphten-liouv', 'zeeman-liouv', 'zeeman-hilb']

_MESSAGE = 'spin numbers in spec must be a vector of positive integers within the system bounds.'


def _dense(x: Any) -> np.ndarray:
    """A dense copy of a state vector or density matrix."""

    return x.toarray() if sps.issparse(x) else np.asarray(x)


def _pair(formalism: str) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """A 1H-13C pair, a state holding several orders, and its L+(1H) and L+(13C) parts."""

    sys = {'magnet': 14.1, 'isotopes': ['1H', '13C']}
    inter: dict[str, Any] = {'zeeman': {'scalar': [1.0, 2.0]}}
    inter['coupling'] = {'scalar': [[None, 10.0], [None, 0.0]]}
    bas = {'formalism': formalism, 'approximation': 'none'}
    spin_system = test_spin_system(sys, inter, bas)
    hz = _dense(state(spin_system, 'Lz', '1H'))
    cz = _dense(state(spin_system, 'Lz', '13C'))
    hzcz = _dense(state(spin_system, ['Lz', 'Lz'], [0, 1]))
    hp = 4 * _dense(state(spin_system, 'L+', '1H'))
    cp = 5 * _dense(state(spin_system, 'L+', '13C'))
    return spin_system, hz + 2 * cz + 3 * hzcz + hp + cp, hp, cp


@pytest.fixture(scope='module', params=_FORMALISMS)
def pair(request: pytest.FixtureRequest) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """The pair, once per formalism."""

    return _pair(request.param)


@pytest.mark.parametrize(
    'spins',
    [
        [0.0, 1.0],
        (0.0, 1.0),
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0], dtype=np.float32),
        [0, 1.0],
        np.array([[0, 1]]),
        np.array([[0], [1]]),
        np.array([[0.0, 1.0]]),
        np.array([[0.0], [1.0]]),
    ],
    ids=[
        'float-list',
        'float-tuple',
        'float-array',
        'float32-array',
        'mixed-list',
        'row',
        'column',
        'float-row',
        'float-col',
    ],
)
def test_every_spelling_of_two_spins_selects_what_the_integer_list_selects(pair, spins):
    """MATLAB: a vector of doubles of either orientation is one spin specification."""

    spin_system, rho, hp, cp = pair
    reference = coherence(spin_system, rho, [[[0, 1], 1]])
    np.testing.assert_array_equal(coherence(spin_system, rho, [[spins, 1]]), reference)
    np.testing.assert_allclose(reference, hp + cp, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    'spin',
    [1.0, np.float64(1.0), np.float32(1.0), np.array(1), np.array(1.0), np.array([[1]]), np.array([[1.0]]), [1.0]],
    ids=['float', 'np.float64', 'np.float32', '0d-int', '0d-float', '1x1-int', '1x1-float', 'one-float'],
)
def test_every_spelling_of_one_spin_selects_what_the_integer_selects(pair, spin):
    """A MATLAB scalar is a 1x1 vector, and {{2,1}} keeps L+(13C) only."""

    spin_system, rho, hp, cp = pair
    reference = coherence(spin_system, rho, [[1, 1]])
    np.testing.assert_array_equal(coherence(spin_system, rho, [[spin, 1]]), reference)
    np.testing.assert_allclose(reference, cp, rtol=0, atol=1e-13)


def test_the_answer_is_the_one_matlab_returned():
    """The sphten-liouv coefficients the .m printed for {{[1 2],1}} and {{[1;2],1}}."""

    spin_system, rho, _, _ = _pair('sphten-liouv')
    expected = np.zeros((16, 1), dtype=complex)
    expected[1] = -5 / np.sqrt(2)
    expected[4] = -4 / np.sqrt(2)
    for spins in ([0.0, 1.0], np.array([[0, 1]]), np.array([[0], [1]])):
        np.testing.assert_allclose(coherence(spin_system, rho, [[spins, 1]]), expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    'empty', [np.zeros((1, 0)), np.zeros((0, 1)), np.zeros((1, 0), dtype=int)], ids=['row', 'column', 'integer-row']
)
def test_an_empty_row_or_column_selects_no_spin(pair, empty):
    """isvector(zeros(1,0)) is true in MATLAB, and {{zeros(1,0),0}} keeps the whole state."""

    spin_system, rho, _, _ = pair
    np.testing.assert_array_equal(coherence(spin_system, rho, [[empty, 0]]), rho)


@pytest.mark.parametrize(
    'spins',
    [np.array([[0, 1], [0, 1]]), np.array([[[0, 1]]]), np.zeros((0, 0)), 0.5, [0.0, 1.5], 2.0, -1.0],
    ids=['matrix', 'three-d', 'empty-matrix', 'half', 'half-in-list', 'past-the-end', 'negative'],
)
def test_grumble_refuses_what_matlab_refuses(pair, spins):
    """The isvector clause and the integrality and range clauses, with the .m's message."""

    spin_system, rho, _, _ = pair
    with pytest.raises(ValueError) as caught:
        coherence(spin_system, rho, [[spins, 1]])
    assert str(caught.value) == _MESSAGE


def test_what_worked_before_gives_what_it_gave(pair):
    """Integers, the other spellings the body takes, and the symbolic forms."""

    spin_system, rho, hp, cp = pair
    np.testing.assert_array_equal(
        coherence(spin_system, rho, [[(0, 1), 1]]), coherence(spin_system, rho, [[[0, 1], 1]])
    )
    np.testing.assert_array_equal(
        coherence(spin_system, rho, [[np.int64(1), 1]]), coherence(spin_system, rho, [[1, 1]])
    )
    np.testing.assert_array_equal(
        coherence(spin_system, rho, [[[True, False], 1]]), coherence(spin_system, rho, [[0, 1]])
    )
    np.testing.assert_array_equal(coherence(spin_system, rho, [[[], 0]]), rho)
    np.testing.assert_array_equal(coherence(spin_system, rho, [['all', 1]]), coherence(spin_system, rho, [[[0, 1], 1]]))
    np.testing.assert_array_equal(
        coherence(spin_system, rho, [['1H', 1], ['13C', 0]]), coherence(spin_system, rho, [[0, 1], [1, 0]])
    )


def test_the_caller_keeps_its_state(pair):
    """MATLAB passes arrays by value."""

    spin_system, rho, _, _ = pair
    before = rho.copy()
    coherence(spin_system, rho, [[[0.0, 1.0], 1]])
    np.testing.assert_array_equal(rho, before)
