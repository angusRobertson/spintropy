"""Tests for experiments/traject.py: the caller's parameters are not written to.

traject.m assigns the decoupled initial state to parameters.rho0, a struct that
MATLAB passes by value, so the caller's parameters.rho0 is the same after the
call. In the first class decouple() and evolution() are replaced by stand-ins:
decouple() halves the state and evolution() records what it was given, so the
test sees which state reached the evolution and whether the caller's dictionary
moved. The second class makes the same call on a real 1H-13C system.

Coverage: SCOPE31-PARTIAL -- this pins the by-value behaviour and the state
that reaches evolution(). The grumble messages are not covered.
"""

from __future__ import annotations

import importlib

import numpy as np
import scipy.sparse as sps

from spintropy import assume, basis, create, hamiltonian, state, traject

MODULE = importlib.import_module('spintropy.experiments.traject')

SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}, 'comp': {'isotopes': ['1H', '13C']}}


def _parameters():
    return {'sweep': 1e3, 'npoints': 4, 'rho0': np.array([[1.0], [2.0]]), 'decouple': ['13C']}


def _install_stand_ins(monkeypatch):
    """decouple() halves the state; evolution() records its arguments and returns a marker."""
    seen = {}

    def fake_decouple(spin_system, L, rho, spins):
        return L, rho / 2

    def fake_evolution(spin_system, L, coil, rho, timestep, nsteps, output):
        seen['rho'] = rho
        seen['timestep'] = timestep
        seen['nsteps'] = nsteps
        seen['output'] = output
        return np.array([[7.0]])

    monkeypatch.setattr(MODULE, 'decouple', fake_decouple)
    monkeypatch.setattr(MODULE, 'evolution', fake_evolution)
    return seen


def _matrices():
    zero = np.zeros((2, 2))
    return zero, zero, zero


class TestTheCallersParametersAreNotWritten:
    """MATLAB's parameters.rho0=... edits a local copy of the struct."""

    def test_the_callers_rho0_is_the_same_array_with_the_same_values(self, monkeypatch):
        _install_stand_ins(monkeypatch)
        parameters = _parameters()
        rho0 = parameters['rho0']
        traject(SPIN_SYSTEM, parameters, *_matrices())
        assert parameters['rho0'] is rho0
        np.testing.assert_array_equal(rho0, [[1.0], [2.0]])

    def test_the_callers_dictionary_gains_and_loses_no_key(self, monkeypatch):
        _install_stand_ins(monkeypatch)
        parameters = _parameters()
        traject(SPIN_SYSTEM, parameters, *_matrices())
        assert sorted(parameters) == ['decouple', 'npoints', 'rho0', 'sweep']

    def test_the_decoupled_state_still_reaches_the_evolution(self, monkeypatch):
        seen = _install_stand_ins(monkeypatch)
        traj = traject(SPIN_SYSTEM, _parameters(), *_matrices())
        np.testing.assert_array_equal(seen['rho'], [[0.5], [1.0]])
        assert seen['timestep'] == 1.0 / 1e3
        assert seen['nsteps'] == 3
        assert seen['output'] == 'trajectory'
        np.testing.assert_array_equal(traj, [[7.0]])

    def test_a_second_call_with_the_same_dictionary_starts_from_the_same_state(self, monkeypatch):
        seen = _install_stand_ins(monkeypatch)
        parameters = _parameters()
        traject(SPIN_SYSTEM, parameters, *_matrices())
        first = seen['rho']
        traject(SPIN_SYSTEM, parameters, *_matrices())
        np.testing.assert_array_equal(seen['rho'], first)


class TestTheFailingCallWithNothingReplaced:
    """The reported call itself on a real 1H-13C system, where decouple() zeroes every row involving 13C."""

    @staticmethod
    def _system_and_generators():
        sys = {'magnet': 14.1, 'isotopes': ['1H', '13C'], 'output': 'hush'}
        couplings = [[None, 140.0], [None, None]]
        inter = {'zeeman': {'scalar': [1.0, 50.0]}, 'coupling': {'scalar': couplings}}
        spin_system = basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
        H, _ = hamiltonian(assume(spin_system, 'nmr'))
        zero = sps.csc_matrix(H.shape, dtype=complex)
        return spin_system, H, zero

    def test_the_callers_state_keeps_its_carbon_rows(self):
        spin_system, H, zero = self._system_and_generators()
        rho0 = state(spin_system, 'Lz', 'all')
        before = rho0.toarray() if sps.issparse(rho0) else np.array(rho0)
        carbon_rows = sps.csc_matrix(spin_system['bas']['basis'])[:, 1].toarray().ravel() != 0
        assert np.any(before[carbon_rows] != 0)

        parameters = {'sweep': 1e3, 'npoints': 8, 'rho0': rho0, 'decouple': ['13C']}
        traject(spin_system, parameters, H, zero, zero)

        after = parameters['rho0']
        after = after.toarray() if sps.issparse(after) else np.array(after)
        np.testing.assert_array_equal(after, before)

    def test_the_trajectory_starts_from_the_decoupled_state_and_repeats(self):
        spin_system, H, zero = self._system_and_generators()
        rho0 = state(spin_system, 'Lz', 'all')
        parameters = {'sweep': 1e3, 'npoints': 8, 'rho0': rho0, 'decouple': ['13C']}
        first = traject(spin_system, parameters, H, zero, zero)
        second = traject(spin_system, parameters, H, zero, zero)

        carbon_rows = sps.csc_matrix(spin_system['bas']['basis'])[:, 1].toarray().ravel() != 0
        first_dense = first.toarray() if sps.issparse(first) else np.asarray(first)
        assert np.all(first_dense[carbon_rows, 0] == 0)
        assert first_dense.shape[1] == 8
        second_dense = second.toarray() if sps.issparse(second) else np.asarray(second)
        np.testing.assert_array_equal(first_dense, second_dense)
