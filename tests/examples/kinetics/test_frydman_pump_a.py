"""Tests for examples/kinetics/frydman_pump_a.py: the trajectory figure.

MATLAB's `plot([Hz' Hx'])` draws each trajectory against the one-based sample
index, where matplotlib's `plot(y)` starts at zero, and the `.m`'s `xlim tight`
puts each panel's x limits on that index. The simulation is replaced by a
stand-in that returns a known trajectory, and the figure drawn is read.

Coverage: PARTIAL -- the figure's panels, proportions and abscissa.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.kinetics.frydman_pump_a as module
from spintropy.kernel.plotting.scale_figure import _MATLAB_FIGURE_INCHES

# The example's own number of time points
NPOINTS = 100


@pytest.fixture
def figure(monkeypatch):
    """Run the example on stand-ins; return the figure it draws, drawn once."""
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'liquid', lambda *args: np.arange(NPOINTS, dtype=float).reshape(1, NPOINTS))
    monkeypatch.setattr(module, 'state', lambda *args: np.ones((1, 1)))
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.frydman_pump_a()
    fig = plt.gcf()
    fig.canvas.draw()
    yield fig
    plt.close('all')


@pytest.fixture
def lines(figure):
    """Every line drawn, in order."""
    return [line for axes in figure.axes for line in axes.lines]


def test_one_figure_is_drawn(figure):
    assert plt.get_fignums() == [figure.number]


def test_two_panels_are_stacked(figure):
    assert len(figure.axes) == 2
    for k, axes in enumerate(figure.axes):
        spec = axes.get_subplotspec()
        assert spec.get_geometry()[:2] == (2, 1)
        assert spec.num1 == k


def test_the_figure_is_one_and_a_half_times_as_tall(figure):
    default_size = np.asarray(_MATLAB_FIGURE_INCHES, dtype=float)
    np.testing.assert_allclose(figure.get_size_inches(), default_size * np.array([1.0, 1.5]))


def test_four_curves_are_drawn(lines):
    assert len(lines) == 4


def test_every_curve_starts_at_sample_one(lines):
    for line in lines:
        np.testing.assert_array_equal(np.asarray(line.get_xdata()), np.arange(1, NPOINTS + 1))


def test_the_y_values_are_untouched(lines):
    for line in lines:
        np.testing.assert_array_equal(np.asarray(line.get_ydata()), np.arange(NPOINTS, dtype=float))


def test_x_limits_sit_on_the_data(figure):
    for axes in figure.axes:
        assert axes.get_xlim() == (1.0, float(NPOINTS))
