"""Tests for experiments/overtone/overtone_a.py.

`overtone_a.m` converts `parameters.sweep` to absolute frequencies on its own copy of the structure.
`overtone_a` must hand the converted sweep on to `slowpass` and leave the caller's dict alone.

What is asserted here:

- **The caller keeps its sweep, and `slowpass` receives the converted one.** The conversion is the
  overtone frequency, `-2*gamma*B0/(2*pi)`, minus the given sweep.

Coverage: SCOPE31-PARTIAL -- this pins the caller's dict and the conversion, with the detection stood
in for.
"""

from __future__ import annotations

import importlib

import numpy as np
import scipy.sparse as sps

from spintropy import spin

module = importlib.import_module('spintropy.experiments.overtone.overtone_a')


def test_the_caller_keeps_its_sweep_and_slowpass_receives_the_converted_one(monkeypatch):
    seen = {}

    def fake_slowpass(_spin_system, parameters, *_rest):
        seen['sweep'] = parameters['sweep']
        return np.zeros(2)

    monkeypatch.setattr(module, 'slowpass', fake_slowpass)
    zeros = sps.csc_matrix((2, 2), dtype=complex)
    sweep = [1000.0, 2000.0]
    parameters = {
        'spins': ['14N'],
        'sweep': sweep,
        'npoints': 2,
        'rho0': np.ones(2, dtype=complex),
        'coil': np.ones(2, dtype=complex),
    }
    module.overtone_a({'inter': {'magnet': 14.1}}, parameters, zeros, zeros, zeros)
    overtone_frequency = -2 * spin('14N')[1] * 14.1 / (2 * np.pi)
    assert seen['sweep'] == [overtone_frequency - 1000.0, overtone_frequency - 2000.0]
    assert parameters['sweep'] is sweep
    assert sweep == [1000.0, 2000.0]


def test_a_second_call_on_the_same_dict_converts_the_sweep_it_was_given(monkeypatch):
    """The conversion is an involution: written back, a second call would undo it and detect the wrong band."""
    seen = []

    def fake_slowpass(_spin_system, parameters, *_rest):
        seen.append(list(parameters['sweep']))
        return np.zeros(2)

    monkeypatch.setattr(module, 'slowpass', fake_slowpass)
    zeros = sps.csc_matrix((2, 2), dtype=complex)
    parameters = {
        'spins': ['14N'],
        'sweep': [1000.0, 2000.0],
        'npoints': 2,
        'rho0': np.ones(2, dtype=complex),
        'coil': np.ones(2, dtype=complex),
    }
    module.overtone_a({'inter': {'magnet': 14.1}}, parameters, zeros, zeros, zeros)
    module.overtone_a({'inter': {'magnet': 14.1}}, parameters, zeros, zeros, zeros)
    assert seen[0] == seen[1]
