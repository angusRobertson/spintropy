"""Tests for experiments/imaging/slice_select_1d.py: the caller's parameters are not written to.

slice_select_1d.m assigns the pulsed and then the rephased state to
parameters.rho0 and hands the struct to basic_1d_hard. MATLAB passes the struct
by value, so the caller's parameters.rho0 is still the initial state afterwards,
while basic_1d_hard sees the evolved one. A second call with the same struct
starts from the same initial state.

operator(), shaped_pulse_af(), evolution() and basic_1d_hard() are replaced by
stand-ins: shaped_pulse_af() adds 1 to the state it is given, evolution() adds
10, and basic_1d_hard() records the state in the parameters it receives.

Coverage: SCOPE31-PARTIAL -- this pins the by-value behaviour, the state
that reaches basic_1d_hard(), and the spin-list clause (any nonempty list of
strings, as upstream accepts). The other grumble messages are not covered.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from spintropy import basis, create, imaging, slice_select_1d, state

MODULE = importlib.import_module('spintropy.experiments.imaging.slice_select_1d')

SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}}
DIM = 2


def _parameters():
    return {
        'spins': ['1H'],
        'npts': 1,
        'rho0': np.array([[1.0], [2.0]]),
        'ss_grad_amp': 1.0,
        'rf_frq_list': [0.0],
        'rf_amp_list': [1.0],
        'rf_dur_list': [1e-3],
        'rf_phi': 0.0,
        'max_rank': 1,
        'sweep': 1e3,
        'npoints': 4,
    }


def _matrices():
    zero = np.zeros((DIM, DIM))
    return zero, zero, zero


def _call(parameters):
    zero = np.zeros((DIM, DIM))
    H, R, K = _matrices()
    return slice_select_1d(SPIN_SYSTEM, parameters, H, R, K, [zero], zero)


def _install_stand_ins(monkeypatch):
    seen: dict[str, list] = {'imaging': []}

    def fake_shaped_pulse_af(spin_system, L, Lx, Ly, rho, *rest):
        return rho + 1.0, None, None

    def fake_basic_1d_hard(spin_system, parameters, H, R, K, G, F):
        seen['imaging'].append(np.array(parameters['rho0'], copy=True))
        return np.array([7.0])

    monkeypatch.setattr(MODULE, 'operator', lambda spin_system, kind, spins: np.eye(DIM))
    monkeypatch.setattr(MODULE, 'shaped_pulse_af', fake_shaped_pulse_af)
    monkeypatch.setattr(MODULE, 'evolution', lambda spin_system, L, coil, rho, *rest: rho + 10.0)
    monkeypatch.setattr(MODULE, 'basic_1d_hard', fake_basic_1d_hard)
    return seen


class TestTheCallersParametersAreNotWritten:
    """MATLAB's parameters.rho0=... edits a local copy of the struct."""

    def test_the_callers_rho0_is_the_same_array_with_the_same_values(self, monkeypatch):
        _install_stand_ins(monkeypatch)
        parameters = _parameters()
        rho0 = parameters['rho0']
        _call(parameters)
        assert parameters['rho0'] is rho0
        np.testing.assert_array_equal(rho0, [[1.0], [2.0]])

    def test_the_evolved_state_still_reaches_the_imaging_step(self, monkeypatch):
        seen = _install_stand_ins(monkeypatch)
        fid = _call(_parameters())
        np.testing.assert_array_equal(seen['imaging'][0], [[12.0], [13.0]])
        np.testing.assert_array_equal(fid, [7.0])

    def test_a_second_call_with_the_same_dictionary_starts_from_the_same_state(self, monkeypatch):
        seen = _install_stand_ins(monkeypatch)
        parameters = _parameters()
        _call(parameters)
        _call(parameters)
        np.testing.assert_array_equal(seen['imaging'][1], seen['imaging'][0])


class TestTheSpinList:
    """slice_select_1d.m accepts any nonempty cell array of character strings and reads spins{1} alone."""

    def test_a_longer_spin_list_runs_on_its_first_name(self, monkeypatch):
        _install_stand_ins(monkeypatch)
        names: list[str] = []

        def recording_operator(spin_system, kind, spins):
            names.append(spins)
            return np.eye(DIM)

        monkeypatch.setattr(MODULE, 'operator', recording_operator)
        parameters = _parameters()
        parameters['spins'] = ['1H', '13C']
        _call(parameters)
        assert names == ['1H']

    def test_the_one_name_list_is_still_accepted(self, monkeypatch):
        _install_stand_ins(monkeypatch)
        _call(_parameters())

    @pytest.mark.parametrize(
        'spins',
        [
            pytest.param([], id='empty'),
            pytest.param('1H', id='string'),
            pytest.param(('1H',), id='tuple'),
            pytest.param(['1H', 3], id='second-not-a-string'),
            pytest.param([3, '1H'], id='first-not-a-string'),
        ],
    )
    def test_anything_but_a_nonempty_list_of_strings_is_refused(self, monkeypatch, spins):
        _install_stand_ins(monkeypatch)
        parameters = _parameters()
        parameters['spins'] = spins
        with pytest.raises(ValueError, match='must be a nonempty list of character strings'):
            _call(parameters)


def _real_fid(spins: list, offset: list | float) -> np.ndarray:
    """Run the real sequence through imaging() on a 1H and 13C pair, with no stand-ins."""
    sys = {'magnet': 5.9, 'isotopes': ['1H', '13C'], 'output': 'hush'}
    inter = {'zeeman': {'scalar': [1.0, 2.0]}, 'coupling': {'scalar': [[0.0, 0.0], [0.0, 0.0]]}}
    spin_system = basis(create(sys, inter), {'formalism': 'sphten-liouv', 'approximation': 'none'})
    npts = 12
    parameters = {
        'spins': spins,
        'offset': offset,
        'sweep': 2000,
        'npoints': 8,
        'decouple': [],
        'axis_units': 'kHz',
        'invert_axis': 1,
        'ss_grad_amp': 5e-3,
        'ro_grad_amp': 5e-3,
        'rf_phi': np.pi / 2,
        'rf_frq_list': [-100.0, 50.0, 100.0],
        'rf_amp_list': 2 * np.pi * 500 * np.ones(3),
        'rf_dur_list': 1e-4 * np.ones(3),
        'max_rank': 2,
        'dims': 0.30,
        'npts': npts,
        'deriv': ['period', 3],
        'rlx_ph': [],
        'rlx_op': [],
        'u': np.zeros((npts, 1)),
        'diff': 0,
        'rho0_ph': [np.ones((npts, 1)), np.ones((npts, 1))],
        'rho0_st': [state(spin_system, 'Lz', '1H'), 3 * state(spin_system, 'Lz', '13C')],
        'coil_ph': [np.ones((npts, 1)), np.ones((npts, 1))],
        'coil_st': [state(spin_system, 'L+', '1H'), state(spin_system, 'L+', '13C')],
    }
    return np.ravel(imaging(spin_system, slice_select_1d, parameters))


def test_the_real_sequence_works_on_the_first_name_of_a_longer_list():
    """spins{1} alone reaches the pulse, so a second name changes nothing and the order of the names matters."""
    one_name = _real_fid(['1H'], 0.0)
    two_names = _real_fid(['1H', '13C'], [0.0, 0.0])
    other_first = _real_fid(['13C', '1H'], [0.0, 0.0])
    scale = np.abs(one_name).max()
    assert np.isfinite(scale) and scale > 0
    np.testing.assert_allclose(two_names, one_name, rtol=0, atol=1e-12 * scale)
    assert np.abs(other_first - one_name).max() > 1e-3 * scale
