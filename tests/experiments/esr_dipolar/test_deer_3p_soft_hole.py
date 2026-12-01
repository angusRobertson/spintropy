"""Tests for experiments/esr_dipolar/deer_3p_soft_hole.py: the caller's parameters are not written to.

deer_3p_soft_hole.m assigns the post-pulse state stack to parameters.rho0, a
struct that MATLAB passes by value, so the caller's parameters.rho0 is still
the initial state afterwards and a second call with the same struct returns
the same answer. sim2liouv() returns the caller's dictionary unchanged in
Liouville space, so an assignment to it inside the experiment would reach the
caller.

sim2liouv(), operator(), shaped_pulse_af(), step() and acquire() are replaced
by stand-ins: shaped_pulse_af() returns a column of its pulse power in units
of 1e7 and records the state it was given, step() doubles its stack, and
acquire() records and returns the state stack it was handed.

Coverage: SCOPE31-PARTIAL -- this pins the by-value behaviour and the stack
that reaches acquire(). The grumble messages are not covered.
"""

from __future__ import annotations

import importlib

import numpy as np

from spintropy import deer_3p_soft_hole

MODULE = importlib.import_module('spintropy.experiments.esr_dipolar.deer_3p_soft_hole')

SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}, 'inter': {'magnet': 3.4}}
DIM = 5


def _parameters():
    return {
        'pulse_frq': [0.0, 1e8, 0.0],
        'pulse_pwr': [1e7, 2e7, 3e7],
        'pulse_dur': [1e-8, 1e-8, 1e-8],
        'pulse_phi': [0.0, 0.0, 0.0],
        'pulse_rnk': [1, 1, 1],
        'offset': 0.0,
        'sweep': 1e9,
        'npoints': 16,
        'rho0': np.arange(1.0, DIM + 1).reshape(DIM, 1),
        'coil': np.ones((DIM, 1)),
        'spins': ['E'],
        'method': 'expm',
    }


def _matrices():
    zero = np.zeros((DIM, DIM))
    return zero, zero, zero


def _install_stand_ins(monkeypatch):
    seen: dict[str, list] = {'pulse_inputs': [], 'acquired': []}

    def fake_sim2liouv(spin_system, parameters, H, R, K):
        return spin_system, parameters, H, R, K

    def fake_shaped_pulse_af(spin_system, L, Ex, Ey, rho, *rest):
        seen['pulse_inputs'].append(np.array(rho, copy=True))
        return np.full(DIM, rest[1] / 1e7), None, None

    def fake_acquire(spin_system, parameters, H, R, K):
        seen['acquired'].append(np.array(parameters['rho0'], copy=True))
        return np.array(parameters['rho0'], copy=True).sum(axis=0)

    monkeypatch.setattr(MODULE, 'sim2liouv', fake_sim2liouv)
    monkeypatch.setattr(MODULE, 'operator', lambda spin_system, kind, spins: np.eye(DIM))
    monkeypatch.setattr(MODULE, 'shaped_pulse_af', fake_shaped_pulse_af)
    monkeypatch.setattr(MODULE, 'step', lambda spin_system, operator, rho, angle: 2 * rho)
    monkeypatch.setattr(MODULE, 'acquire', fake_acquire)
    return seen


class TestTheCallersParametersAreNotWritten:
    """MATLAB's parameters.rho0=... edits a local copy of the struct."""

    def test_the_callers_rho0_is_the_same_array_with_the_same_values(self, monkeypatch):
        _install_stand_ins(monkeypatch)
        parameters = _parameters()
        rho0 = parameters['rho0']
        deer_3p_soft_hole(SPIN_SYSTEM, parameters, *_matrices())
        assert parameters['rho0'] is rho0
        np.testing.assert_array_equal(rho0, np.arange(1.0, DIM + 1).reshape(DIM, 1))

    def test_the_stacked_state_still_reaches_acquire(self, monkeypatch):
        seen = _install_stand_ins(monkeypatch)
        fids = deer_3p_soft_hole(SPIN_SYSTEM, _parameters(), *_matrices())
        expected = 2 * np.column_stack(
            [np.arange(1.0, DIM + 1), np.full(DIM, 1.0), np.full(DIM, 2.0), np.full(DIM, 3.0)]
        )
        np.testing.assert_array_equal(seen['acquired'][0], expected)
        np.testing.assert_array_equal(fids, expected.sum(axis=0))

    def test_a_second_call_with_the_same_dictionary_gives_the_same_fids(self, monkeypatch):
        seen = _install_stand_ins(monkeypatch)
        parameters = _parameters()
        first = deer_3p_soft_hole(SPIN_SYSTEM, parameters, *_matrices())
        second = deer_3p_soft_hole(SPIN_SYSTEM, parameters, *_matrices())
        np.testing.assert_array_equal(first[:4], second[:4])
        for pulse_input in seen['pulse_inputs']:
            assert pulse_input.shape == (DIM, 1)
