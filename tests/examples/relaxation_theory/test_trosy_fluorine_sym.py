"""Tests for examples/relaxation_theory/trosy_fluorine_sym.py: the axes of its three figures.

The .m draws `bar(lin_freq,[c_tro_dd' c_tro_csa' -abs(c_tro_xc')],'stacked')`.
MATLAB stacks the negative series below zero and the positive ones above it,
measured in R2025b: a stacked bar of the series [1 2 3], [0.5 1 2], [-0.25 -0.5 -1]
ends the third at [-0.25 -0.5 -1], where the positive two end at [1 2 3] and
[1.5 3 5]. MATLAB's bars are 0.8 of the spacing of their x values wide, its bar
chart draws a baseline at zero, and its automatic limits end on ticks with no
margin: MATLAB's own figures of this example run from 200 to 800 MHz in the two
line plots and from -80 to 80 Hz in the bar chart. The example is analytical and
cheap, so it runs for real and its figures are read.

Coverage: PARTIAL -- the axis limits, the bars and the baseline of the figures.
"""

from __future__ import annotations

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spintropy.examples.relaxation_theory.trosy_fluorine_sym as module

# The example's own number of field points
FIELD_POINTS = 20


@pytest.fixture(scope='module')
def figures():
    """Run the example once; return the limits, bars and lines of each figure it opens."""
    open_before = set(plt.get_fignums())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plt, 'show', lambda *args, **kwargs: None)
        patch.setattr(module, 'spinach_capture', lambda **outputs: None, raising=False)
        module.trosy_fluorine_sym()
    summaries = []
    for number in plt.get_fignums():
        if number in open_before:
            continue
        axes_obj = plt.figure(number).axes[0]
        summaries.append(
            {
                'xlim': axes_obj.get_xlim(),
                'ylim': axes_obj.get_ylim(),
                'bars': [
                    (patch.get_x(), patch.get_width(), patch.get_y(), patch.get_height()) for patch in axes_obj.patches
                ],
                'lines': [(np.asarray(line.get_xdata()), np.asarray(line.get_ydata())) for line in axes_obj.lines],
            }
        )
        plt.close(number)
    return summaries


@pytest.fixture(scope='module')
def bars(figures):
    """The bars of the third figure as (bottom, top) pairs per series."""
    patches = figures[2]['bars']
    assert len(patches) == 3 * FIELD_POINTS
    return [
        [(bottom, bottom + height) for _, _, bottom, height in patches[start : start + FIELD_POINTS]]
        for start in (0, FIELD_POINTS, 2 * FIELD_POINTS)
    ]


def test_the_example_draws_three_figures(figures):
    assert len(figures) == 3


def test_the_negative_series_starts_at_zero_and_ends_below_it(bars):
    starts = np.array([pair[0] for pair in bars[2]])
    ends = np.array([pair[1] for pair in bars[2]])
    assert np.all(starts == 0)
    assert np.all(ends <= 0)
    assert np.any(ends < 0)


def test_the_positive_series_stack_above_zero(bars):
    dd_tops = np.array([pair[1] for pair in bars[0]])
    csa_bottoms = np.array([pair[0] for pair in bars[1]])
    np.testing.assert_array_equal(csa_bottoms, dd_tops)


@pytest.mark.parametrize('index', [0, 1])
def test_the_line_plots_run_from_200_to_800_mhz(figures, index):
    np.testing.assert_allclose(figures[index]['xlim'], (200.0, 800.0))


@pytest.mark.parametrize(('index', 'limits'), [(0, (0.0, 1200.0)), (1, (0.0, 140.0))])
def test_the_line_plots_keep_the_y_limits_of_the_m(figures, index, limits):
    np.testing.assert_allclose(figures[index]['ylim'], limits)


def test_the_bar_chart_runs_from_minus_80_to_80_hz(figures):
    np.testing.assert_allclose(figures[2]['ylim'], (-80.0, 80.0))


def test_the_bars_are_four_fifths_of_the_field_step_wide(figures):
    widths = np.array([width for _, width, _, _ in figures[2]['bars']])
    np.testing.assert_allclose(widths, 0.8 * 600.0 / (FIELD_POINTS - 1))


def test_the_bars_are_centred_on_the_fields(figures):
    centres = np.array([left + width / 2 for left, width, _, _ in figures[2]['bars']])
    np.testing.assert_allclose(centres, np.tile(np.linspace(200, 800, FIELD_POINTS), 3))


def test_the_bar_chart_draws_one_baseline_across_the_axes_at_zero(figures):
    lines = figures[2]['lines']
    assert len(lines) == 1
    np.testing.assert_array_equal(lines[0][0], [0, 1])
    np.testing.assert_array_equal(lines[0][1], [0, 0])
