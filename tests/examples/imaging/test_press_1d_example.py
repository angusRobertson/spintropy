"""Tests for examples/imaging/press_1d_example.py: the two 'pixels' panels.

MATLAB's `plot(Y)` draws Y against the one-based index 1:numel(Y), where
matplotlib's `plot(y)` starts at zero. The example is too costly for a unit
test, so every call that builds or propagates the spin system is replaced by a
stand-in, and the lines drawn in the first two panels are read.

Coverage: PARTIAL -- the abscissa of the phantom and excitation profile panels.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.imaging.press_1d_example as module

# The example's own pixel count
NPTS = 100


@pytest.fixture
def lines(monkeypatch):
    """Run the example on stand-ins; return the first line of panels one and two."""
    answers = iter([np.arange(NPTS, dtype=float).reshape(NPTS, 1), np.ones(8, dtype=complex)])
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'state', lambda *args: np.zeros(1))
    monkeypatch.setattr(module, 'relaxation', lambda spin_system: None)
    monkeypatch.setattr(module, 'imaging', lambda *args: next(answers))
    monkeypatch.setattr(module, 'apodisation', lambda spin_system, fid, window: fid)
    monkeypatch.setattr(module, 'plot_1d', lambda *args: None)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.press_1d_example()
    figure = plt.gcf()
    found = [figure.axes[0].lines[0], figure.axes[1].lines[0]]
    yield found
    plt.close('all')


def test_the_phantom_panel_starts_at_pixel_one(lines):
    np.testing.assert_array_equal(np.asarray(lines[0].get_xdata()).ravel(), np.arange(1, NPTS + 1))


def test_the_excitation_profile_panel_starts_at_pixel_one(lines):
    np.testing.assert_array_equal(np.asarray(lines[1].get_xdata()).ravel(), np.arange(1, NPTS + 1))


def test_the_y_values_are_untouched(lines):
    np.testing.assert_array_equal(np.asarray(lines[1].get_ydata()).ravel(), np.arange(NPTS, dtype=float))
