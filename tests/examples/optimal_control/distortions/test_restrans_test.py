"""Tests for examples/optimal_control/distortions/restrans_test.py: the two panels.

The .m calls restrans with no outputs inside each subplot, so restrans itself draws
the panel: the user, input and output waveforms, six series, against time in seconds.
The example asks for the same plot with diagnostic_plot=True. restrans runs for real in
the panel test, and the example has no number to compare, so what is drawn is read.

Coverage: PARTIAL -- what is drawn; the pulse is random.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.optimal_control.distortions.restrans_test as module
from spintropy import restrans


def test_each_panel_has_the_six_series_of_the_diagnostic_plot(monkeypatch):
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.restrans_test()
    panels = plt.gcf().axes
    series = [len(panel.lines) for panel in panels]
    labels = [panel.get_xlabel() for panel in panels]
    titles = [panel.get_title() for panel in panels]
    time_spans = [panel.lines[-1].get_xdata().max() for panel in panels]
    plt.close('all')
    assert series == [6, 6]
    assert labels == ['time, seconds', 'time, seconds']
    assert titles == [r'$^{1}$H @ 14.1 Tesla', r'$^{15}$N @ 14.1 Tesla']
    # 51 slices of one microsecond, on an axis in seconds
    assert time_spans == pytest.approx([51e-6, 51e-6], rel=0.01)


def test_each_call_draws_into_its_own_panel_with_the_arguments_of_the_m(monkeypatch):
    calls = []

    def recording_restrans(*args, **keywords):
        calls.append((args[2:], keywords, plt.gca()))
        return np.zeros(2), np.zeros(2), 1.0

    monkeypatch.setattr(module, 'restrans', recording_restrans)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.restrans_test()
    plt.close('all')
    assert [call[0] for call in calls] == [
        (1e-6, 2 * np.pi * 600e6, 50, 'pwc', 100),
        (1e-6, 2 * np.pi * 60e6, 50, 'pwc', 100),
    ]
    assert [call[1] for call in calls] == [{'diagnostic_plot': True}, {'diagnostic_plot': True}]
    assert calls[0][2] is not calls[1][2]


def test_restrans_itself_draws_six_series_when_asked():
    plt.close('all')
    plt.figure()
    pulse = np.random.randn(11, 2)
    restrans(pulse[:, 0], pulse[:, 1], 1e-6, 2 * np.pi * 60e6, 50, 'pwc', 100, diagnostic_plot=True)
    series = len(plt.gca().lines)
    plt.close('all')
    assert series == 6
