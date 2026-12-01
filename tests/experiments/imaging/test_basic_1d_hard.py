"""Tests for experiments/imaging/basic_1d_hard.py.

`basic_1d_hard.m` carries its state through `parameters.rho0` of its own copy of the structure. The
function must hand the final state on to `acquire` and leave the caller's dict alone.

What is asserted here:

- **The caller keeps the state it passed, and `acquire` receives the prepared one.**

Coverage: SCOPE31-PARTIAL -- this pins the caller's dict, with the pulses, the evolution and the
acquisition stood in for. It does not pin any number of the sequence.
"""

from __future__ import annotations

import importlib

import numpy as np
import scipy.sparse as sps

module = importlib.import_module('spintropy.experiments.imaging.basic_1d_hard')


def test_the_caller_keeps_its_state_and_acquire_receives_the_prepared_one(monkeypatch):
    zeros = sps.csc_matrix((2, 2), dtype=complex)
    prepared = np.array([5.0, 6.0], dtype=complex)
    seen = {}

    def fake_acquire(_spin_system, parameters, *_rest):
        seen['rho0'] = parameters['rho0']
        return np.zeros(2)

    monkeypatch.setattr(module, 'operator', lambda *_args: zeros)
    monkeypatch.setattr(module, 'step', lambda _spin_system, _operator, rho, _angle: rho)
    monkeypatch.setattr(module, 'evolution', lambda *_args: prepared)
    monkeypatch.setattr(module, 'acquire', fake_acquire)
    parameters = {
        'spins': ['1H'],
        'npts': 1,
        'rho0': np.ones(2, dtype=complex),
        'ro_grad_amp': 0.1,
        'sweep': 1.0e4,
        'npoints': 2,
    }
    before = dict(parameters)
    spin_system = {'bas': {'formalism': 'sphten-liouv'}}
    module.basic_1d_hard(spin_system, parameters, zeros, zeros, zeros, [zeros], zeros)
    assert seen['rho0'] is prepared
    assert parameters.keys() == before.keys()
    assert parameters['rho0'] is before['rho0']
