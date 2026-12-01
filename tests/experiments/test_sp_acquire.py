"""Tests for experiments/sp_acquire.py.

`sp_acquire.m` applies its soft pulse to `parameters.rho0` of its own copy of the structure.
`sp_acquire` must hand the pulsed state on to `acquire` and leave the caller's dict alone.

What is asserted here:

- **The caller keeps the state it passed, and `acquire` receives the pulsed one.**

Coverage: SCOPE31-PARTIAL -- this pins the caller's dict, with the pulse and the acquisition stood in
for. It does not pin any number of the sequence.
"""

from __future__ import annotations

import importlib

import numpy as np
import scipy.sparse as sps

module = importlib.import_module('spintropy.experiments.sp_acquire')

EP = sps.csc_matrix(np.array([[0.0, 2.0], [0.0, 0.0]], dtype=complex))


def test_the_caller_keeps_its_state_and_acquire_receives_the_pulsed_one(monkeypatch):
    pulsed = np.array([5.0, 6.0], dtype=complex)
    seen = {}

    def fake_acquire(_spin_system, parameters, *_rest):
        seen['rho0'] = parameters['rho0']
        return np.zeros(2)

    monkeypatch.setattr(module, 'operator', lambda *_args: EP)
    monkeypatch.setattr(module, 'shaped_pulse_af', lambda *_args: (pulsed, None, None))
    monkeypatch.setattr(module, 'acquire', fake_acquire)
    parameters = {
        'spc_dim': 1,
        'spins': ['1H'],
        'pulse_frq': np.array([1000.0]),
        'pulse_pwr': np.array([5.0e4]),
        'pulse_dur': np.array([1.0e-3]),
        'pulse_phi': 0.0,
        'pulse_rnk': 2,
        'offset': 100.0,
        'rho0': np.ones(2, dtype=complex),
        'coil': np.ones(2, dtype=complex),
        'method': 'expm',
        'sweep': 1.0e4,
        'npoints': 2,
    }
    before = dict(parameters)
    zeros = sps.csc_matrix((2, 2), dtype=complex)
    module.sp_acquire({'bas': {'formalism': 'sphten-liouv'}}, parameters, zeros, zeros, zeros)
    assert seen['rho0'] is pulsed
    assert parameters.keys() == before.keys()
    assert parameters['rho0'] is before['rho0']
