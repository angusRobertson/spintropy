"""Tests for experiments/imaging/press_1d.py.

`press_1d.m` carries its state through `parameters.rho0` of its own copy of the structure.
`press_1d` must hand the final state on to `acquire` and leave the caller's dict alone.

What is asserted here:

- **The caller keeps the state it passed, and `acquire` receives the prepared one.**

Coverage: SCOPE31-PARTIAL -- this pins the caller's dict, with the pulse, the evolution and the
acquisition stood in for. It does not pin any number of the sequence.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import scipy.sparse as sps

from spintropy import basis, create, imaging, state
from spintropy.experiments.imaging.press_1d import _grumble

module = importlib.import_module('spintropy.experiments.imaging.press_1d')


def test_the_caller_keeps_its_state_and_acquire_receives_the_prepared_one(monkeypatch):
    zeros = sps.csc_matrix((2, 2), dtype=complex)
    prepared = np.array([5.0, 6.0], dtype=complex)
    seen = {}

    def fake_acquire(_spin_system, parameters, *_rest):
        seen['rho0'] = parameters['rho0']
        return np.zeros(2)

    monkeypatch.setattr(module, 'operator', lambda *_args: zeros)
    monkeypatch.setattr(module, 'shaped_pulse_af', lambda *_args: (np.ones(2), None, None))
    monkeypatch.setattr(module, 'evolution', lambda *_args: prepared)
    monkeypatch.setattr(module, 'acquire', fake_acquire)
    parameters = {
        'spins': ['1H'],
        'npts': 1,
        'rho0': np.ones(2, dtype=complex),
        'ss_grad_amp': 0.1,
        'rf_frq_list': [0.0],
        'rf_amp_list': [1.0],
        'rf_dur_list': [1e-3],
        'rf_phi': [0.0],
        'max_rank': 1,
    }
    before = dict(parameters)
    spin_system = {'bas': {'formalism': 'sphten-liouv'}}
    module.press_1d(spin_system, parameters, zeros, zeros, zeros, [zeros], zeros)
    assert seen['rho0'] is prepared
    assert parameters.keys() == before.keys()
    assert parameters['rho0'] is before['rho0']


SPIN_SYSTEM = {'bas': {'formalism': 'sphten-liouv'}}
MATRIX = sps.eye(2, format='csc')

# What the grumbler asks for after the spin list, which a list it accepts therefore reaches
NEXT_CLAUSE = "parameters['npts'] field must be present."


def _check(spins) -> None:
    """Call the grumbler with consistent operands and a parameter dictionary that holds the spin list."""
    parameters = {}
    parameters['spins'] = spins
    _grumble(SPIN_SYSTEM, parameters, MATRIX, MATRIX, MATRIX, [MATRIX, MATRIX], MATRIX)


@pytest.mark.parametrize(
    'spins',
    [
        pytest.param(['1H'], id='one-name'),
        pytest.param(['1H', '13C'], id='two-names'),
        pytest.param(['1H', '13C', '31P'], id='three-names'),
    ],
)
def test_a_nonempty_list_of_strings_passes_the_spin_clause(spins):
    """press_1d.m accepts any nonempty cell array of character strings, and reads spins{1} alone."""
    with pytest.raises(ValueError) as excinfo:
        _check(spins)
    assert str(excinfo.value) == NEXT_CLAUSE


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
def test_anything_but_a_nonempty_list_of_strings_is_refused(spins):
    with pytest.raises(ValueError, match='must be a nonempty list of character strings'):
        _check(spins)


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
    return np.ravel(imaging(spin_system, module.press_1d, parameters))


def test_the_real_sequence_works_on_the_first_name_of_a_longer_list():
    """spins{1} alone reaches the pulses, so a second name changes nothing and the order of the names matters."""
    one_name = _real_fid(['1H'], 0.0)
    two_names = _real_fid(['1H', '13C'], [0.0, 0.0])
    other_first = _real_fid(['13C', '1H'], [0.0, 0.0])
    scale = np.abs(one_name).max()
    assert np.isfinite(scale) and scale > 0
    np.testing.assert_allclose(two_names, one_name, rtol=0, atol=1e-12 * scale)
    assert np.abs(other_first - one_name).max() > 1e-3 * scale
