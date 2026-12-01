"""Tests for experiments/nqr/nqr_pa.py.

`nqr_pa.m` applies its pulse to `parameters.rho0` of its own copy of the structure. `nqr_pa` must hand
the pulsed state on to `slowpass` and leave the caller's dict alone.

What is asserted here:

- **The caller keeps the state it passed, and `slowpass` receives the pulsed one.**

Coverage: SCOPE31-PARTIAL -- this pins the caller's dict, with the pulse and the detection stood in
for. It does not pin any number of the sequence.
"""

from __future__ import annotations

import importlib

import numpy as np
import scipy.sparse as sps

module = importlib.import_module('spintropy.experiments.nqr.nqr_pa')


def test_the_caller_keeps_its_state_and_slowpass_receives_the_pulsed_one(monkeypatch):
    pulsed = np.array([5.0, 6.0], dtype=complex)
    seen = {}

    def fake_slowpass(_spin_system, parameters, *_rest):
        seen['rho0'] = parameters['rho0']
        return np.zeros(2)

    monkeypatch.setattr(module, 'shaped_pulse_af', lambda *_args: (pulsed, None, None))
    monkeypatch.setattr(module, 'slowpass', fake_slowpass)
    zeros = sps.csc_matrix((2, 2), dtype=complex)
    parameters = {
        'spc_dim': 1,
        'Lx': zeros,
        'Ly': zeros,
        'rf_frq': 1000.0,
        'rf_pwr': 5.0e4,
        'rf_dur': 1.0e-3,
        'rho0': np.ones(2, dtype=complex),
        'coil': np.ones(2, dtype=complex),
        'sweep': [1.0e4, 2.0e4],
        'npoints': 2,
    }
    before = dict(parameters)
    module.nqr_pa({'bas': {'formalism': 'sphten-liouv'}}, parameters, zeros, zeros, zeros)
    assert seen['rho0'] is pulsed
    assert parameters.keys() == before.keys()
    assert parameters['rho0'] is before['rho0']
