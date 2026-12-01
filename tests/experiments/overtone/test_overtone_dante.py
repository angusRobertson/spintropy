"""Tests for experiments/overtone/overtone_dante.py.

`overtone_dante.m` applies its pulse train to `parameters.rho0` of its own copy of the structure.
`overtone_dante` must hand the pulsed state on to `overtone_a` and leave the caller's dict alone.

What is asserted here:

- **The caller keeps the state it passed, and `overtone_a` receives the pulsed one.**

Coverage: SCOPE31-PARTIAL -- this pins the caller's dict, with the pulse train and the detection stood
in for. It does not pin any number of the sequence.
"""

from __future__ import annotations

import importlib

import numpy as np
import scipy.sparse as sps

module = importlib.import_module('spintropy.experiments.overtone.overtone_dante')


def test_the_caller_keeps_its_state_and_overtone_a_receives_the_pulsed_one(monkeypatch):
    zeros = sps.csc_matrix((2, 2), dtype=complex)
    pulsed = np.array([5.0, 6.0], dtype=complex)
    seen = {}

    def fake_overtone_a(_spin_system, parameters, *_rest):
        seen['rho0'] = parameters['rho0']
        return np.zeros(2)

    monkeypatch.setattr(module, 'average', lambda *_args: zeros)
    monkeypatch.setattr(module, 'propagator', lambda *_args: zeros)
    monkeypatch.setattr(module, 'clean_up', lambda _spin_system, operand, _tolerance: operand)
    monkeypatch.setattr(module, 'multiprop', lambda *_args: pulsed)
    monkeypatch.setattr(module, 'overtone_a', fake_overtone_a)
    parameters = {
        'spc_dim': 1,
        'spins': ['14N'],
        'Lx': zeros,
        'rate': 1.0e4,
        'pulse_num': 2,
        'pulse_dur': 1.0e-6,
        'pulse_amp': 5.0e4,
        'n_periods': 3,
        'rf_frq': 1000.0,
        'rho0': np.ones(2, dtype=complex),
        'coil': np.ones(2, dtype=complex),
        'sweep': [1.0e4, 2.0e4],
        'npoints': 2,
    }
    before = dict(parameters)
    spin_system = {'inter': {'magnet': 14.1}, 'tols': {'prop_chop': 1e-10}}
    module.overtone_dante(spin_system, parameters, zeros, zeros, zeros)
    assert seen['rho0'] is pulsed
    assert parameters.keys() == before.keys()
    assert parameters['rho0'] is before['rho0']
