"""Tests for experiments/overtone/overtone_cp.py.

`overtone_cp.m` applies its contact pulse to `parameters.rho0` of its own copy of the structure.
`overtone_cp` must hand the pulsed state on to `overtone_a` and leave the caller's dict alone.

What is asserted here:

- **The caller keeps the state it passed, and `overtone_a` receives the pulsed one**, by both methods.

Coverage: SCOPE31-PARTIAL -- this pins the caller's dict, with the pulse and the detection stood in
for. It does not pin any number of the sequence.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import scipy.sparse as sps

module = importlib.import_module('spintropy.experiments.overtone.overtone_cp')


@pytest.mark.parametrize('method', ['average', 'fplanck'])
def test_the_caller_keeps_its_state_and_overtone_a_receives_the_pulsed_one(monkeypatch, method):
    zeros = sps.csc_matrix((2, 2), dtype=complex)
    pulsed = np.array([5.0, 6.0], dtype=complex)
    seen = {}

    def fake_overtone_a(_spin_system, parameters, *_rest):
        seen['rho0'] = parameters['rho0']
        return np.zeros(2)

    monkeypatch.setattr(module, 'average', lambda *_args: zeros)
    monkeypatch.setattr(module, 'propagator', lambda *_args: sps.identity(2, format='csc') * 0)
    monkeypatch.setattr(module, 'shaped_pulse_af', lambda *_args: (pulsed, None, None))
    monkeypatch.setattr(module, 'overtone_a', fake_overtone_a)
    parameters = {
        'spc_dim': 1,
        'spins': ['14N'],
        'Nx': zeros,
        'Hx': zeros,
        'method': method,
        'rf_frq': 1000.0,
        'rf_pwr': [5.0e4, 6.0e4],
        'rf_dur': 1.0e-3,
        'rho0': np.ones(2, dtype=complex),
        'coil': np.ones(2, dtype=complex),
        'sweep': [1.0e4, 2.0e4],
        'npoints': 2,
    }
    before = dict(parameters)
    module.overtone_cp({'inter': {'magnet': 14.1}}, parameters, zeros, zeros, zeros)
    assert parameters.keys() == before.keys()
    assert parameters['rho0'] is before['rho0']
    if method == 'fplanck':
        assert seen['rho0'] is pulsed
    else:
        np.testing.assert_array_equal(seen['rho0'], np.zeros(2))
