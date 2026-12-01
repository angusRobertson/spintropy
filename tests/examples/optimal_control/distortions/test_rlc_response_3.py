"""Tests for examples/optimal_control/distortions/rlc_response_3.py: the distortion figure.

The .m ends with `kfigure(); restrans(CLx',CLy',control.pulse_dt(1),...,'pwl_tsc',100)`,
which with no outputs draws the user, input and time-shift-compensated output
waveforms into that new figure. The optimisation is replaced by stand-ins and the
final call is read.

Coverage: PARTIAL -- the final restrans call only.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

import spintropy.examples.optimal_control.distortions.rlc_response_3 as module


def test_the_distortion_is_drawn_into_a_figure_of_its_own(monkeypatch):
    # Record each restrans call with the figures open at that moment
    calls = []

    def recording_restrans(*args, **keywords):
        calls.append((args, keywords, plt.get_fignums()))

    # Replace the spin system and the optimisation with stand-ins, and restrans with the recorder
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'drifts', lambda *args: ([], None))
    monkeypatch.setattr(module, 'state', lambda *args: 1.0)
    monkeypatch.setattr(module, 'spnorm', lambda rho: 1.0)
    monkeypatch.setattr(module, 'operator', lambda *args: 0)
    monkeypatch.setattr(module, 'optimcon', lambda spin_system, control: spin_system)
    monkeypatch.setattr(module, 'fmaxnewton', lambda *args: (np.ones((2, 76)), None))
    monkeypatch.setattr(module, 'restrans', recording_restrans)
    # Run the example on a clean figure list and read its one restrans call
    plt.close('all')
    module.rlc_response_3()
    plt.close('all')
    assert len(calls) == 1
    args, keywords, figures_at_the_call = calls[0]
    assert keywords == {'diagnostic_plot': True}
    assert args[4:] == (200, 'pwl_tsc', 100)
    assert len(figures_at_the_call) == 1
