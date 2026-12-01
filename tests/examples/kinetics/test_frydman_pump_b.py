"""Tests for examples/kinetics/frydman_pump_b.py: the trajectory panels.

MATLAB's `plot([Hz' Hx'])` draws each trajectory against the one-based sample
index, where matplotlib's `plot(y)` starts at zero. The simulation is replaced by
a stand-in that returns a known trajectory, and the lines drawn are read.

Coverage: PARTIAL -- the abscissa of the three panels.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.kinetics.frydman_pump_b as module

# The example's own number of time points
NPOINTS = 100


@pytest.fixture
def lines(monkeypatch):
    """Run the example on stand-ins; return every line drawn, in order."""
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'liquid', lambda *args: np.arange(NPOINTS, dtype=float).reshape(1, NPOINTS))
    monkeypatch.setattr(module, 'state', lambda *args: np.ones((1, 1)))
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.frydman_pump_b()
    found = [line for axes in plt.gcf().axes for line in axes.lines]
    yield found
    plt.close('all')


def test_six_curves_are_drawn(lines):
    assert len(lines) == 6


def test_every_curve_starts_at_sample_one(lines):
    for line in lines:
        np.testing.assert_array_equal(np.asarray(line.get_xdata()), np.arange(1, NPOINTS + 1))


def test_the_y_values_are_untouched(lines):
    for line in lines:
        np.testing.assert_array_equal(np.asarray(line.get_ydata()), np.arange(NPOINTS, dtype=float))
