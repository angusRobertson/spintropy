"""Tests for kernel/plotting/cylgrid.py.

The grid is drawn on the figure's current axes, and its vertical tick labels are
the text MATLAB's num2str gives for each tick.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spintropy import cylgrid, num2str


@pytest.fixture(autouse=True)
def _close_figures():
    """Start and finish each test with no open figure."""
    plt.close('all')
    yield
    plt.close('all')


def _tick_labels(axes) -> list[str]:
    """Return the text of every label that starts with a blank, which are the vertical ticks."""
    return [text.get_text() for text in axes.texts if text.get_text().startswith(' ')]


def test_the_grid_goes_to_the_current_axes_not_the_first():
    """With two panels and the second current, the second one is drawn on and hidden."""
    figure = plt.figure()
    first = figure.add_subplot(1, 2, 1, projection='3d')
    second = figure.add_subplot(1, 2, 2, projection='3d')
    cylgrid(-1, 2, 3)
    assert len(first.lines) == 0
    assert len(second.lines) > 0
    np.testing.assert_allclose(second.get_xlim(), [-3.6, 3.6])
    assert first.get_xlim() != pytest.approx((-3.6, 3.6))


def test_the_vertical_tick_labels_have_five_significant_digits():
    """cylgrid(0, 12.3456, 1) has a first tick of -1.23456, which num2str prints as -1.2346."""
    cylgrid(0, 12.3456, 1)
    labels = _tick_labels(plt.gcf().axes[0])
    assert labels[0] == ' -1.2346'


def test_every_tick_label_is_the_num2str_of_its_tick():
    """The seven labels are a blank and num2str of the seven ticks."""
    zmin, zmax = 0.0, 12.3456
    zgap = 0.1 * (zmax - zmin)
    cylgrid(zmin, zmax, 1)
    ticks = np.linspace(zmin - zgap, zmax + zgap, 7)
    assert _tick_labels(plt.gcf().axes[0]) == [' ' + num2str(tick) for tick in ticks]


def test_a_large_whole_tick_prints_as_an_integer():
    """A tick of seven digits prints in full, where '%.4g' gave an exponent."""
    cylgrid(0, 1000000, 1)
    labels = _tick_labels(plt.gcf().axes[0])
    assert 'e+' not in ' '.join(labels)


def test_an_axes_passed_in_is_used():
    """An explicit ax receives the grid whatever the current axes is."""
    figure = plt.figure()
    target = figure.add_subplot(1, 2, 1, projection='3d')
    figure.add_subplot(1, 2, 2, projection='3d')
    cylgrid(-1, 2, 3, ax=target)
    assert len(target.lines) > 0


def test_the_current_panel_is_the_one_drawn_on_wherever_it_stands_in_the_figure():
    """With the middle of three panels current, only that one gets the grid, the limits and the hidden axes."""
    figure = plt.figure()
    first = figure.add_subplot(1, 3, 1, projection='3d')
    middle = figure.add_subplot(1, 3, 2, projection='3d')
    last = figure.add_subplot(1, 3, 3, projection='3d')
    figure.sca(middle)
    cylgrid(-1, 2, 3)
    assert [len(panel.lines) > 0 for panel in (first, middle, last)] == [False, True, False]
    np.testing.assert_allclose(middle.get_xlim(), [-3.6, 3.6])
    assert first.get_xlim() != pytest.approx((-3.6, 3.6))
    assert last.get_xlim() != pytest.approx((-3.6, 3.6))


def test_a_lower_bound_not_below_the_upper_is_refused():
    """The grumble refuses zmin >= zmax."""
    with pytest.raises(ValueError, match='zmin must be smaller than zmax'):
        cylgrid(2, 1, 3)
