"""Tests for examples/relaxation_theory/sle_esr_nitroxide_1.py: the layout of its figure.

The .m opens one figure with `kfigure()` and draws the SLE spectrum into
`subplot(1,2,1)` and the Redfield spectrum into `subplot(1,2,2)` of it. kfigure
sets no size, so the figure keeps the default 560 by 420 proportions, and each of
the two side-by-side panels is taller than it is wide: MATLAB's own figure of this
example draws each plot box about 283 pixels wide and 514 tall. Each panel holds
one line on a GHz laboratory-frame axis that runs from high frequency to low. The
two simulations are replaced by a fixed line shape; the spin system is built for
real, because the frequency axis is computed from it.

Coverage: PARTIAL -- the figure count, its proportions, the place, title and line
of each panel, and the direction of the frequency axis.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.relaxation_theory.sle_esr_nitroxide_1 as module

# The example's own number of spectrum points
SPECTRUM_POINTS = 1024


def _line_shape(*args, **kwargs):
    """A fixed complex Lorentzian line in place of a simulated spectrum."""
    grid = np.linspace(-1.0, 1.0, SPECTRUM_POINTS)
    return 1.0 / (0.05 + 1j * grid)


@pytest.fixture(scope='module')
def figures():
    """Run the example once on stand-in spectra; return the figures it opens, drawn."""
    open_before = set(plt.get_fignums())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, 'gridfree', _line_shape)
        patch.setattr(module, 'liquid', _line_shape)
        patch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        module.sle_esr_nitroxide_1()
    opened = [plt.figure(number) for number in plt.get_fignums() if number not in open_before]
    for figure in opened:
        figure.canvas.draw()
    yield opened
    for figure in opened:
        plt.close(figure)


@pytest.fixture(scope='module')
def panels(figures):
    """The axes of the one figure, in the order they were made."""
    assert len(figures) == 1
    return figures[0].axes


def test_the_example_draws_one_figure(figures):
    assert len(figures) == 1


def test_the_figure_keeps_the_default_four_by_three_proportions(figures):
    width, height = figures[0].get_size_inches()
    assert width / height == pytest.approx(560 / 420)


def test_the_figure_holds_two_panels_side_by_side_on_one_row(panels):
    assert len(panels) == 2
    places = [axes_obj.get_subplotspec() for axes_obj in panels]
    assert [place.get_geometry()[:2] for place in places] == [(1, 2), (1, 2)]
    assert [place.colspan.start for place in places] == [0, 1]


def test_each_panel_is_taller_than_it_is_wide(figures, panels):
    # The drawn box, in inches: MATLAB's boxes are about 283 by 514 pixels
    width_in, height_in = figures[0].get_size_inches()
    for axes_obj in panels:
        box = axes_obj.get_position()
        assert box.height * height_in > box.width * width_in


def test_the_redfield_panel_is_right_of_the_sle_panel_at_the_same_height(panels):
    left_box, right_box = (axes_obj.get_position() for axes_obj in panels)
    assert right_box.x0 > left_box.x1
    assert right_box.y0 == pytest.approx(left_box.y0)
    assert right_box.y1 == pytest.approx(left_box.y1)


def test_the_panels_are_titled_sle_then_brw(panels):
    assert [axes_obj.get_title() for axes_obj in panels] == ['SLE', 'BRW']


def test_each_panel_holds_one_line_of_the_whole_spectrum(panels):
    for axes_obj in panels:
        assert len(axes_obj.get_lines()) == 1
        assert np.asarray(axes_obj.get_lines()[0].get_ydata()).size == SPECTRUM_POINTS


def test_each_frequency_axis_runs_from_high_to_low(panels):
    for axes_obj in panels:
        frequencies = np.asarray(axes_obj.get_lines()[0].get_xdata())
        left, right = axes_obj.get_xlim()
        assert axes_obj.xaxis_inverted()
        assert left == pytest.approx(frequencies.max())
        assert right == pytest.approx(frequencies.min())
