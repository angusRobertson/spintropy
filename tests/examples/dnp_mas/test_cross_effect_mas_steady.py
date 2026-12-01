"""Tests for examples/dnp_mas/cross_effect_mas_steady.py: the printed enhancement factor.

The .m prints `num2str(enh_factor)`, a scalar at about five significant digits.
The example is far too slow for a unit test, so every call that builds or
propagates the spin system is replaced by a one-dimensional stand-in and the
printed line is read.

Coverage: PARTIAL -- the printed line only.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sps

import spintropy.examples.dnp_mas.cross_effect_mas_steady as module


def test_the_enhancement_factor_is_printed_to_five_significant_digits(monkeypatch, capsys):
    # One-by-one stand-ins: the steady state is 123.456789012345 and the equilibrium value is one
    monkeypatch.setattr(module, 'create', lambda sys, inter: {'sys': {}})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'rotor_stack', lambda *args: ([sps.eye(1, format='csc')], None))
    monkeypatch.setattr(module, 'operator', lambda *args: sps.eye(1, format='csc'))
    monkeypatch.setattr(module, 'relaxation', lambda spin_system: sps.eye(1, format='csc'))
    monkeypatch.setattr(module, 'propagator', lambda *args: sps.eye(1, format='csc'))
    monkeypatch.setattr(module, 'steady', lambda *args: np.array([123.456789012345]))
    monkeypatch.setattr(module, 'trajan', lambda *args: None)
    monkeypatch.setattr(module, 'assume', lambda spin_system, label: spin_system)
    monkeypatch.setattr(module, 'hamiltonian', lambda *args: (None, None))
    monkeypatch.setattr(module, 'equilibrium', lambda *args: np.ones((1, 1)))
    monkeypatch.setattr(module, 'state', lambda *args: np.ones((1, 1)))
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    module.cross_effect_mas_steady()
    plt.close('all')
    assert capsys.readouterr().out == 'Enhancement factor: 123.4568\n'
