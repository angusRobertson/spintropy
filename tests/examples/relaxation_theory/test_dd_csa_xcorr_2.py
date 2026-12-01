"""Tests for examples/relaxation_theory/dd_csa_xcorr_2.py: the limits of the plotted axes.

The .m sets `set(gca,'XDir','reverse')` and then `xlim tight`; the direction
survives the limits, so the highest frequency is drawn on the left. In
matplotlib the direction lives only in the order of the limits, so an ascending
`plt.xlim` after an inversion undoes it. The .m then sets `ylim padded`, the
data range plus about 7% of it at each end, where matplotlib's autoscale adds
5%. The simulation is replaced by stand-ins and the axes the example leaves are
read.

Coverage: PARTIAL -- the direction and limits of the frequency axis and the
padding of the vertical axis.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.relaxation_theory.dd_csa_xcorr_2 as module


@pytest.fixture
def axes(monkeypatch):
    """Run the example on stand-ins; return the axes it draws."""
    monkeypatch.setattr(module, 'gparse', lambda path: None)
    monkeypatch.setattr(module, 'g2spinach', lambda *args: ({}, {}))
    monkeypatch.setattr(module, 'create', lambda sys, inter: {})
    monkeypatch.setattr(module, 'basis', lambda spin_system, bas: spin_system)
    monkeypatch.setattr(module, 'assume', lambda spin_system, label: spin_system)
    monkeypatch.setattr(module, 'hamiltonian', lambda *args, **kwargs: (0, 0))
    monkeypatch.setattr(module, 'relaxation', lambda spin_system: 0)
    monkeypatch.setattr(module, 'frqoffset', lambda spin_system, L, parameters: L)
    monkeypatch.setattr(module, 'operator', lambda *args: 0)
    monkeypatch.setattr(module, 'state', lambda *args: 0)
    monkeypatch.setattr(module, 'equilibrium', lambda *args: 0)
    monkeypatch.setattr(module, 'step', lambda spin_system, operator, rho, angle: rho)
    monkeypatch.setattr(module, 'evolution', lambda *args: np.ones(128, dtype=complex))
    monkeypatch.setattr(module, 'apodisation', lambda spin_system, fid, window: fid)
    monkeypatch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)
    plt.close('all')
    module.dd_csa_xcorr_2()
    yield plt.gcf().axes[0]
    plt.close('all')


def test_the_axis_is_reversed(axes):
    assert axes.xaxis_inverted()


def test_the_highest_frequency_is_at_the_left_edge(axes):
    left, right = axes.get_xlim()
    assert left > right
    assert left == pytest.approx(-521 + 25, abs=0.2)


def test_the_drawn_spectrum_has_its_highest_frequency_on_the_screen_left(axes):
    # What MATLAB's XDir reverse means on the screen, read from the data transform and not the limits
    frequencies = np.asarray(axes.lines[0].get_xdata())
    highest_pixel = axes.transData.transform((frequencies.max(), 0.0))[0]
    lowest_pixel = axes.transData.transform((frequencies.min(), 0.0))[0]
    assert highest_pixel < lowest_pixel


def test_the_vertical_limits_are_the_data_range_padded_by_seven_percent(axes):
    # MATLAB's ylim padded: the range of every drawn spectrum, widened by 7% of it at each end
    ordinates = np.concatenate([np.asarray(line.get_ydata()) for line in axes.lines])
    data_range = ordinates.max() - ordinates.min()
    bottom, top = axes.get_ylim()
    assert data_range > 0
    assert bottom == pytest.approx(ordinates.min() - 0.07 * data_range, rel=1e-9)
    assert top == pytest.approx(ordinates.max() + 0.07 * data_range, rel=1e-9)
