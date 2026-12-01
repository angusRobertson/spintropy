"""Contract tests for src/spintropy/matlab/axes_defaults.py.

axes_defaults gives one axes MATLAB R2025b's default styles: 0.5 pt lines,
hollow plot markers, MATLAB's common exponent, fewer ticks only where their
labels would overlap, and MATLAB's text sizes and bold title. The tests apply it
to an axes of a plain matplotlib figure, as any figure opener may, and read the
artists back. The exponent cases are MATLAB's own, measured on R2025b with the
limits set by hand: the limits, the exponent MATLAB wrote, and the one the
function writes for the same limits.
"""

from __future__ import annotations

import importlib
import pickle

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.ticker import FormatStrFormatter  # noqa: E402

from spintropy import kbox  # noqa: E402
from spintropy.matlab.axes_defaults import _matlab_exponent, _measured, axes_defaults  # noqa: E402

# The module itself, whose private helpers some tests call by name
AXES_DEFAULTS_MODULE = importlib.import_module('spintropy.matlab.axes_defaults')

# The minus sign matplotlib writes, U+2212
MINUS = chr(8722)

# Limits and the exponent MATLAB R2025b wrote for them (0: no exponent), measured with the limits set by hand
# fmt: off
MATLAB_EXPONENTS = [
    ((0.0, 1e-6), -6), ((1e-12, 1e-6), -7), ((-1e-12, 1e-6), -7), ((-1e-6, 1e-6), -6), ((5e-7, 1e-6), -7),
    ((9.9e-7, 1.1e-6), -6), ((0.0, 2e-6), -6), ((-2e-12, 2e-6), -7), ((-1e-6, 2e-6), -6), ((-7.5e-7, 1.5e-6), -7),
    ((0.0, 1e5), 4), ((0.0, 2e5), 5), ((-1e5, 1e5), 5), ((-4e4, 1e5), 4), ((0.0, 1.5e4), 0), ((0.0, 2e4), 4),
    ((0.0, 0.008), -3), ((0.0, 0.01), 0), ((-0.004, 0.01), -3), ((0.0, 0.015), 0), ((1000.1, 1000.5), 0),
    ((-2.04e-9, 2e-5), -6), ((0.0, 2.5e-5), -5), ((-6.524e-7, 2.0057e-5), -6), ((-1.48e-22, 1.5e-5), -6),
]
# fmt: on


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def _styled_axes(rows: int = 1, figsize: tuple[float, float] = (560.0 / 99.0, 420.0 / 99.0)):
    """A plain figure's subplot in a column of rows, given the defaults."""
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(rows, 1, 1)
    axes_defaults(ax)
    return fig, ax


@pytest.mark.parametrize('limits, exponent', MATLAB_EXPONENTS)
def test_the_exponent_is_matlabs_for_these_limits(limits, exponent):
    """The power of ten MATLAB R2025b factored out of the tick labels for each pair of limits."""
    assert _matlab_exponent(*limits) == exponent


def test_lines_are_half_a_point_unless_the_caller_gives_a_width():
    """plot, axvline and hlines lines are 0.5 pt; linewidth=, lw= and a later set_linewidth stand."""
    with matplotlib.rc_context({'lines.linewidth': 1.5}):
        fig, ax = _styled_axes()
        plain = ax.plot([0.0, 1.0], [0.0, 1.0])[0]
        vertical = ax.axvline(0.5)
        segments = ax.hlines([0.2, 0.4], 0.0, 1.0)
        named = ax.plot([0.0, 1.0], [1.0, 0.0], linewidth=2.0)[0]
        aliased = ax.plot([0.0, 1.0], [0.5, 0.5], lw=3.0)[0]
        later = ax.plot([0.0, 1.0], [0.2, 0.2])[0]
        later.set_linewidth(4.0)
        fig.canvas.draw()
    assert plain.get_linewidth() == pytest.approx(0.5)
    assert vertical.get_linewidth() == pytest.approx(0.5)
    np.testing.assert_allclose(segments.get_linewidths(), 0.5)
    assert (named.get_linewidth(), aliased.get_linewidth(), later.get_linewidth()) == (2.0, 3.0, 4.0)


def test_markers_are_hollow_and_edged_as_wide_as_their_line():
    """'o' is hollow with a 0.5 pt edge in the line's colour; mfc=, mew= and '.' keep matplotlib's."""
    fig, ax = _styled_axes()
    hollow = ax.plot([0.0, 1.0], [0.0, 1.0], 'bo')[0]
    faced = ax.plot([0.0, 1.0], [1.0, 0.0], 'o', mfc='r', mew=2.0)[0]
    dots = ax.plot([0.0, 1.0], [0.5, 0.5], '.')[0]
    assert hollow.get_markerfacecolor() == 'none'
    assert matplotlib.colors.same_color(hollow.get_markeredgecolor(), 'b')
    assert hollow.get_markeredgewidth() == pytest.approx(0.5)
    assert matplotlib.colors.same_color(faced.get_markerfacecolor(), 'r')
    assert faced.get_markeredgewidth() == pytest.approx(2.0)
    assert dots.get_markerfacecolor() != 'none'


def test_error_bar_caps_are_six_points_long_unless_the_caller_gives_a_size():
    """errorbar draws MATLAB's 6 pt caps, 0.5 pt wide; a capsize the caller passes stands."""
    fig, ax = _styled_axes()
    plain = ax.errorbar([1.0, 2.0], [1.0, 2.0], yerr=[0.3, 0.3])
    own = ax.errorbar([1.0, 2.0], [2.0, 1.0], xerr=[0.3, 0.3], capsize=1.0)
    plain_caps = plain.lines[1]
    assert len(plain_caps) == 2
    assert [cap.get_markersize() for cap in plain_caps] == [pytest.approx(6.0)] * 2
    assert [cap.get_markeredgewidth() for cap in plain_caps] == [pytest.approx(0.5)] * 2
    assert [cap.get_markersize() for cap in own.lines[1]] == [pytest.approx(2.0)] * 2


def test_the_exponent_is_written_in_mathtext_with_matplotlibs_decimals():
    """Ticks 0.0005 to 0.002 read 0.5 to 2.0 under x10^-3, and there is no additive offset."""
    fig, ax = _styled_axes()
    ax.plot([0.0, 1.0], [0.0, 0.002])
    ax.set_ylim(0.0, 0.002)
    ax.set_yticks([0.0005, 0.001, 0.0015, 0.002])
    near = fig.add_subplot(2, 1, 2)
    axes_defaults(near)
    near.plot([0.0, 1.0], [1000.1, 1000.5])
    near.set_ylim(1000.1, 1000.5)
    fig.canvas.draw()
    assert ax.yaxis.get_offset_text().get_text() == r'$\times\mathdefault{10^{%s3}}$' % MINUS
    assert [label.get_text() for label in ax.get_yticklabels()] == ['0.5', '1.0', '1.5', '2.0']
    assert near.yaxis.get_offset_text().get_text() == ''


def test_the_formatter_state_is_read_under_either_of_matplotlibs_names():
    """Tick locations and the order of magnitude are read under the public names older matplotlibs give them."""

    # A stand-in holding only the public names, as matplotlib 3.10's ScalarFormatter does
    class PublicNames:
        locs = [0.0005, 0.001]
        orderOfMagnitude = -3

    read = AXES_DEFAULTS_MODULE._formatter_state
    assert read(PublicNames(), 'locs') == [0.0005, 0.001]
    assert read(PublicNames(), 'orderOfMagnitude') == -3
    with pytest.raises(AttributeError):
        read(object(), 'orderOfMagnitude')


def test_tick_labels_are_measured_by_their_advances():
    """Two digits measure twice one: the box includes the glyphs' side bearings, as MATLAB's text extent does."""
    one = _measured('0', 12.0, ('sans-serif',), False)[0]
    two = _measured('00', 12.0, ('sans-serif',), False)[0]
    assert two == pytest.approx(2.0 * one, rel=1e-9)


def test_a_formatter_or_settings_of_the_callers_stand():
    """A formatter the caller sets, and settings the caller makes on this one, are kept, and a scale reset is redone."""
    fig, ax = _styled_axes()
    ax.plot([0.0, 1.0], [0.0, 2.5e-5])
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1e'))
    other = fig.add_subplot(2, 1, 2)
    axes_defaults(other)
    other.plot([0.0, 1.0], [0.0, 2.5e-5])
    other.ticklabel_format(axis='y', style='sci', scilimits=(-6, -6))
    fig.canvas.draw()
    assert isinstance(ax.yaxis.get_major_formatter(), FormatStrFormatter)
    assert other.yaxis.get_offset_text().get_text() == '1e' + MINUS + '6'
    other.set_yscale('linear')
    axes_defaults(other)
    fig.canvas.draw()
    assert other.yaxis.get_offset_text().get_text() == r'$\times\mathdefault{10^{%s5}}$' % MINUS


def test_labels_titles_and_small_subplots_take_matlabs_sizes():
    """Labels 11 pt, a bold 11 pt title however it is set, and 9 / 9.9 pt in a subplot of a two-row column."""
    fig, ax = _styled_axes()
    ax.set_xlabel('time, s')
    ax.set_title('title')
    assert ax.xaxis.label.get_fontsize() == pytest.approx(11.0)
    assert (ax.title.get_fontsize(), ax.title.get_fontweight()) == (pytest.approx(11.0), 'bold')
    small_fig, small = _styled_axes(rows=2)
    small.set_title('title')
    assert small.xaxis.get_ticklabels()[0].get_fontsize() == pytest.approx(9.0)
    assert small.yaxis.label.get_fontsize() == pytest.approx(9.9)
    assert small.title.get_fontsize() == pytest.approx(9.9)


def test_a_cleared_axes_takes_the_defaults_again():
    """cla() resets matplotlib's texts and scales; the axes is given MATLAB's again."""
    fig, ax = _styled_axes()
    ax.set_xlabel('first', fontsize=20)
    ax.cla()
    ax.set_xlabel('second')
    line = ax.plot([0.0, 1.0], [0.0, 2.5e-5])[0]
    fig.canvas.draw()
    assert ax.xaxis.label.get_fontsize() == pytest.approx(11.0)
    assert line.get_linewidth() == pytest.approx(0.5)
    assert ax.yaxis.get_offset_text().get_text() == r'$\times\mathdefault{10^{%s5}}$' % MINUS


def test_overlapping_tick_labels_are_thinned_and_clear_ones_kept():
    """At 12 pt, 0 to 0.0225 s loses ticks until its labels clear; 0 to 1 keeps matplotlib's six."""
    fig, ax = _styled_axes()
    ax.plot([0.0, 0.0225], [0.0, 1.0])
    ax.set_xlim(0.0, 0.0225)
    ax.tick_params(labelsize=12)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = sorted(
        (
            tick.label1.get_window_extent(renderer)
            for tick in ax.xaxis.get_major_ticks()
            if 0.0 <= tick.get_loc() <= 0.0225
        ),
        key=lambda box: box.x0,
    )
    assert all(later.x0 >= earlier.x1 for earlier, later in zip(boxes, boxes[1:]))
    clear_fig, clear = _styled_axes()
    clear.plot([0.0, 1.0], [0.0, 1.0])
    clear.set_xlim(0.0, 1.0)
    clear_fig.canvas.draw()
    np.testing.assert_allclose(clear.get_xticks(), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize('size, clearance', [(10.0, 0.73), (12.0, 2.73)])
def test_labels_must_clear_by_matlabs_gap_at_their_size(size, clearance):
    """Labels 0.0000 to 0.0150 overlap 0.1 pt inside the clearance and clear 0.1 pt outside it: 0.73 pt, MATLAB's
    tex labels', at 10 pt, and 2.73 pt, MATLAB's LaTeX labels', at the k-helpers' 12 pt."""
    ticks = np.linspace(0.0, 0.015, 7)
    width = _measured('0.0000', size, ('sans-serif',), False)[0]
    verdicts = []
    for gap in (clearance - 0.1, clearance + 0.1):
        fig = plt.figure(figsize=(6.0 * (width + gap) / 72.0, 1.0))
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        axes_defaults(ax)
        ax.set_xlim(0.0, 0.015)
        ax.tick_params(labelsize=size)
        verdicts.append(AXES_DEFAULTS_MODULE._labels_overlap(ax.xaxis, ticks, 0.0, 0.015))
    assert verdicts == [True, False]


def test_twelve_point_labels_take_matlabs_latex_steps():
    """A 259 pt axis from 0 to 0.015 at 12 pt takes 0.005 steps, where its 0.0025 steps would leave 1.18 pt."""
    fig = plt.figure(figsize=(259.0 / 72.0 / 0.8, 2.0))
    ax = fig.add_axes((0.1, 0.2, 0.8, 0.7))
    axes_defaults(ax)
    ax.plot([0.0, 0.015], [0.0, 1.0])
    ax.set_xlim(0.0, 0.015)
    ax.tick_params(labelsize=12)
    fig.canvas.draw()
    np.testing.assert_allclose(ax.get_xticks(), [0.0, 0.005, 0.01, 0.015], rtol=0.0, atol=1e-12)


def test_a_colour_bars_overlapping_tick_labels_are_thinned():
    """A 151.6 pt colour bar over 1334.6 to 13346 at 10 pt takes matplotlib's 2500 steps, whose 10000 and 12500
    overlap; the bar takes fewer ticks until its labels clear, and a locator the caller gives stands."""
    fig = plt.figure(figsize=(4.0, 2.0))
    bar_axes = fig.add_axes((0.1, 0.5, 151.6 / 72.0 / 4.0, 0.1))
    colourbar = fig.colorbar(ScalarMappable(norm=Normalize(1334.6, 13346.0)), cax=bar_axes, orientation='horizontal')
    axes_defaults(colourbar.ax)
    bar_axes.tick_params(labelsize=10)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    low, high = sorted(bar_axes.get_xlim())
    boxes = sorted(
        (
            tick.label1.get_window_extent(renderer)
            for tick in bar_axes.xaxis.get_major_ticks()
            if (low <= tick.get_loc() <= high) and tick.label1.get_text()
        ),
        key=lambda box: box.x0,
    )
    assert len(boxes) >= 2
    assert all(later.x0 >= earlier.x1 for earlier, later in zip(boxes, boxes[1:]))
    own_fig = plt.figure(figsize=(4.0, 2.0))
    own_axes = own_fig.add_axes((0.1, 0.5, 151.6 / 72.0 / 4.0, 0.1))
    own = own_fig.colorbar(
        ScalarMappable(norm=Normalize(1334.6, 13346.0)), cax=own_axes, orientation='horizontal', ticks=[2000, 9000]
    )
    axes_defaults(own.ax)
    own_fig.canvas.draw()
    np.testing.assert_allclose(own.get_ticks(), [2000.0, 9000.0], rtol=0.0, atol=1e-9)


def test_tick_marks_point_inward_unless_the_caller_points_them():
    """Both axes' tick marks point into the box, a colour bar's too; a direction the caller sets stands."""
    fig, ax = _styled_axes()
    image = ax.imshow(np.eye(3))
    colourbar = fig.colorbar(image)
    axes_defaults(colourbar.ax)
    own = fig.add_subplot(2, 1, 2)
    axes_defaults(own)
    own.tick_params(axis='x', direction='out')
    fig.canvas.draw()
    axes_defaults(own)
    assert ax.xaxis.get_tick_params(which='major')['direction'] == 'in'
    assert ax.yaxis.get_tick_params(which='minor')['direction'] == 'in'
    assert colourbar.long_axis.get_tick_params(which='major')['direction'] == 'in'
    assert own.xaxis.get_tick_params(which='major')['direction'] == 'out'
    assert own.yaxis.get_tick_params(which='major')['direction'] == 'in'


def test_major_tick_marks_are_a_hundredth_of_the_longer_side_unless_the_caller_sizes_them():
    """An axes 357.12 pt wide takes 3.5712 pt ticks, and follows its figure's size; a length the caller sets stands."""
    fig, ax = _styled_axes()
    own = fig.add_subplot(2, 1, 2)
    axes_defaults(own)
    own.tick_params(axis='y', length=7.0)
    fig.set_size_inches(12.8, 4.8)
    for axes in fig.axes:
        axes_defaults(axes)
    assert ax.xaxis.get_tick_params(which='major')['length'] == pytest.approx(0.01 * 0.775 * 12.8 * 72.0)
    assert ax.yaxis.get_tick_params(which='major')['length'] == pytest.approx(0.01 * 0.775 * 12.8 * 72.0)
    assert own.yaxis.get_tick_params(which='major')['length'] == pytest.approx(7.0)


def test_tick_marks_are_repeated_on_the_top_and_right_edges_that_are_drawn():
    """A boxed axes repeats its tick marks on top and right, without labels; a hidden edge, an axes with no frame,
    and the caller's own tick_params keep theirs, and the choice follows the edges at each call."""
    fig, ax = _styled_axes()
    ax.plot([0.0, 1.0], [0.0, 1.0])
    open_top = fig.add_subplot(2, 2, 3)
    axes_defaults(open_top)
    open_top.spines['top'].set_visible(False)
    unframed = fig.add_subplot(2, 2, 4)
    axes_defaults(unframed)
    unframed.set_frame_on(False)
    own = fig.add_subplot(3, 1, 2)
    axes_defaults(own)
    own.tick_params(right=False)
    for axes in fig.axes:
        axes_defaults(axes)
    top_ticks = [tick.tick2line.get_visible() for tick in ax.xaxis.get_major_ticks()]
    assert top_ticks and all(top_ticks)
    assert not any(tick.label2.get_visible() for tick in ax.xaxis.get_major_ticks())
    assert ax.yaxis.get_tick_params(which='major')['right'] is True
    assert open_top.xaxis.get_tick_params(which='major')['top'] is False
    assert open_top.yaxis.get_tick_params(which='major')['right'] is True
    assert unframed.xaxis.get_tick_params(which='major')['top'] is False
    assert own.yaxis.get_tick_params(which='major')['right'] is False
    assert own.xaxis.get_tick_params(which='major')['top'] is True
    open_top.spines['top'].set_visible(True)
    axes_defaults(open_top)
    assert open_top.xaxis.get_tick_params(which='major')['top'] is True


def test_outward_tick_marks_are_repeated_on_a_boxed_axes_and_not_on_a_kbox_frame():
    """Outward tick marks the caller chose are repeated on top and right while the box is drawn, as MATLAB R2025b
    draws TickDir 'out' with Box on; kbox's tickless frame hides those edges, and with them the repeated marks."""
    fig, boxed = _styled_axes(rows=2)
    boxed.imshow(np.arange(12.0).reshape(3, 4))
    boxed.tick_params(direction='out')
    framed = fig.add_subplot(2, 1, 2)
    axes_defaults(framed)
    framed.imshow(np.arange(12.0).reshape(3, 4))
    framed.tick_params(direction='out')
    kbox(ax=framed)
    for axes in (boxed, framed):
        axes_defaults(axes)
    assert boxed.xaxis.get_tick_params(which='major')['direction'] == 'out'
    assert boxed.xaxis.get_tick_params(which='major')['top'] is True
    assert boxed.yaxis.get_tick_params(which='major')['right'] is True
    assert framed.yaxis.get_tick_params(which='major')['direction'] == 'out'
    assert framed.xaxis.get_tick_params(which='major')['top'] is False
    assert framed.yaxis.get_tick_params(which='major')['right'] is False


def test_refuses_what_is_not_an_axes():
    """Anything but an Axes is refused with an informative message."""
    with pytest.raises(ValueError, match='matplotlib Axes'):
        axes_defaults('not an axes')


def test_an_axes_with_the_defaults_pickles_and_keeps_them():
    """A figure whose axes has the defaults pickles, and the unpickled axes still draws MATLAB's lines."""
    fig, ax = _styled_axes()
    ax.plot([0.0, 1.0], [0.0, 2.5e-5])
    copied = pickle.loads(pickle.dumps(fig))
    copied_ax = copied.axes[0]
    line = copied_ax.plot([0.0, 1.0], [1e-5, 0.0])[0]
    copied.canvas.draw()
    assert line.get_linewidth() == pytest.approx(0.5)
    assert copied_ax.yaxis.get_offset_text().get_text() == r'$\times\mathdefault{10^{%s5}}$' % MINUS
