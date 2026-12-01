"""Tests for experiments/spen/ufmq.py.

`ufmq.m` writes `G{1}=gpuArray(G{1})` on its own copy of the cell array. `ufmq` must not put a device
array into the list its caller still holds.

What is asserted here:

- **The caller's gradient list keeps its element through the GPU upload.** No device is needed: the
  upload is stood in for, and the run stops once it has passed that element.

Coverage: SCOPE31-PARTIAL -- this pins the upload of the gradient. It does not run the sequence.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import scipy.sparse as sps

module = importlib.import_module('spintropy.experiments.spen.ufmq')


class _PastTheGradient(Exception):
    """Stops the run at the upload after the gradient's."""


def test_the_callers_gradient_list_keeps_its_element_through_the_upload(monkeypatch):
    zeros = sps.csc_matrix((2, 2), dtype=complex)
    uploads = []

    def fake_to_gpu(operand):
        uploads.append(operand)
        if len(uploads) == 3:
            raise _PastTheGradient
        return operand.copy()

    monkeypatch.setattr(module, 'to_gpu', fake_to_gpu)
    monkeypatch.setattr(module, '_grumble', lambda *_args: None)
    monkeypatch.setattr(module, 'operator', lambda *_args: zeros)
    monkeypatch.setattr(module, 'chirp_pulse', lambda *_args: (np.ones(2),) * 7)
    monkeypatch.setattr(module, 'step', lambda _spin_system, _operator, rho, _angle: rho)
    monkeypatch.setattr(module, 'evolution', lambda _spin_system, _L, _coil, rho, *_rest: rho)
    monkeypatch.setattr(module, 'coherence', lambda _spin_system, rho, _spec: rho)
    monkeypatch.setattr(module, 'shaped_pulse_xy', lambda *args: (args[5], None, None))
    parameters = {
        'spins': ['1H'],
        'npts': 1,
        'rho0': np.ones(2, dtype=complex),
        'coil': np.ones(2, dtype=complex),
        'pulsenpoints': 2,
        'Te': 1e-3,
        'BW': 1e3,
        'nWURST': 2,
        'chirptype': 'wurst',
        'Ge': 0.1,
        'Ga': 0.1,
        'delay': 1e-3,
        'mqorder': 1,
        'npoints': 2,
        'deltat': 1e-5,
        'nloops': 1,
    }
    spin_system = {'sys': {'enable': ['gpu']}}
    gradient = sps.csc_matrix((2, 2), dtype=complex)
    gradients = [gradient]
    with pytest.raises(_PastTheGradient):
        module.ufmq(spin_system, parameters, zeros, zeros, zeros, gradients, zeros)
    assert gradients[0] is gradient
