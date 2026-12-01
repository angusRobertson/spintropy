"""Contract tests for src/spintropy/kernel/plotting/kxlabel.py.

kxlabel.m labels the x axis and then sets the whole axes' FontSize to 12. In
MATLAB R2025b that one property puts every tick label of the axes, and the
exponent label of each axis, at 12 points, and every axis label and the title
at 1.1 times that, 13.2 points, replacing whatever size each was given before,
the size passed to kxlabel itself among them; another axes keeps its own
sizes. Those sizes were read off the axes in MATLAB after the same calls, in
the same orders, as the tests below make, and they are the numbers asserted.
"""

from __future__ import annotations

from unittest import mock

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from spintropy import kxlabel, ktitle  # noqa: E402

# Sizes, in points, that MATLAB gives the tick labels, each axis label and the title after kxlabel.m
MATLAB_TICK_LABEL_SIZE = 12
MATLAB_LABEL_SIZE = 13.2
MATLAB_TITLE_SIZE = 13.2


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def two_line_axes(projection=None):
    """An axes of its own figure holding two lines, as the MATLAB measurement drew them."""
    fig = plt.figure()
    ax = fig.add_subplot(projection=projection)
    if projection == '3d':
        ax.plot(np.arange(1, 11), np.arange(1, 11), np.arange(1, 11) ** 2)
    else:
        ax.plot(np.arange(1, 11))
        ax.plot(np.arange(2, 12))
    return ax


def tick_label_sizes(axis, minor=False):
    """The sizes of an axis' tick labels once the figure is drawn, one entry per distinct size."""
    axis.axes.figure.canvas.draw()
    return {label.get_fontsize() for label in axis.get_ticklabels(minor=minor)}


def test_the_label_goes_on_the_current_axes():
    """With no ax=, the label goes on plt.gca(), as MATLAB's goes on gca."""
    ax = two_line_axes()
    kxlabel('time, s')
    assert ax.get_xlabel() == 'time, s'


def test_every_tick_label_of_the_axes_is_twelve_points():
    """MATLAB's axes FontSize sizes both rulers, so the y tick labels are 12 points too."""
    ax = two_line_axes()
    kxlabel('time, s')
    assert tick_label_sizes(ax.xaxis) == {MATLAB_TICK_LABEL_SIZE}
    assert tick_label_sizes(ax.yaxis) == {MATLAB_TICK_LABEL_SIZE}


def test_minor_tick_labels_are_twelve_points_too():
    """A logarithmic axis that spans less than a decade labels its minor ticks, at the same 12 points."""
    fig = plt.figure()
    ax = fig.add_subplot()
    ax.plot([2.0, 3.0, 4.0, 5.0])
    ax.set_yscale('log')
    kxlabel('time, s')
    fig.canvas.draw()
    assert any(label.get_text() for label in ax.yaxis.get_ticklabels(minor=True))
    assert tick_label_sizes(ax.yaxis, minor=True) == {MATLAB_TICK_LABEL_SIZE}


def test_the_offset_text_of_each_axis_is_twelve_points():
    """MATLAB draws an axis' exponent label at its tick labels' size."""
    fig = plt.figure()
    ax = fig.add_subplot()
    ax.plot(np.arange(1, 11) * 1e6, np.arange(1, 11) * 1e-6)
    kxlabel('time, s')
    fig.canvas.draw()
    assert ax.xaxis.get_offset_text().get_text() != ''
    assert ax.yaxis.get_offset_text().get_text() != ''
    assert ax.xaxis.get_offset_text().get_fontsize() == MATLAB_TICK_LABEL_SIZE
    assert ax.yaxis.get_offset_text().get_fontsize() == MATLAB_TICK_LABEL_SIZE


def test_every_axis_label_is_one_point_one_times_twelve():
    """Both axis labels take 13.2 points, the empty y label too, and a y label set later keeps it."""
    ax = two_line_axes()
    kxlabel('time, s')
    assert ax.xaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)
    assert ax.yaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)
    ax.set_ylabel('signal')
    assert ax.yaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)


@pytest.mark.parametrize('make_title', ['plain', 'ktitle'])
def test_a_title_made_before_is_one_point_one_times_twelve(make_title):
    """A title that exists when kxlabel runs, plain or bold, takes 13.2 points, and keeps its weight."""
    ax = two_line_axes()
    if make_title == 'plain':
        ax.set_title('plain')
    else:
        ktitle('Title')
    weight = ax.title.get_fontweight()
    kxlabel('time, s')
    assert ax.title.get_fontsize() == pytest.approx(MATLAB_TITLE_SIZE)
    assert ax.title.get_fontweight() == weight


def test_sizes_given_before_are_replaced():
    """A y tick size of 8, a y label of 8 points and a title of 20 points all take kxlabel's sizes."""
    ax = two_line_axes()
    ax.yaxis.set_tick_params(labelsize=8)
    ax.set_ylabel('manual', fontsize=8)
    ax.set_title('manual', fontsize=20)
    kxlabel('time, s')
    assert tick_label_sizes(ax.yaxis) == {MATLAB_TICK_LABEL_SIZE}
    assert ax.yaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)
    assert ax.title.get_fontsize() == pytest.approx(MATLAB_TITLE_SIZE)


def test_a_size_passed_to_kxlabel_is_replaced():
    """kxlabel('x','FontSize',8) still ends at 13.2 points: the axes' FontSize is set after the label."""
    ax = two_line_axes()
    kxlabel('time, s', fontsize=8)
    assert ax.xaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)


def test_a_label_set_after_keeps_the_size():
    """A plain x label set after kxlabel replaces the text and keeps 13.2 points."""
    ax = two_line_axes()
    kxlabel('first')
    ax.set_xlabel('second')
    assert ax.get_xlabel() == 'second'
    assert ax.xaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)


def test_three_dimensional_axes_size_the_z_axis_too():
    """On 3-D axes the z ruler and the z label take the axes' FontSize as well."""
    ax = two_line_axes(projection='3d')
    kxlabel('x')
    assert tick_label_sizes(ax.zaxis) == {MATLAB_TICK_LABEL_SIZE}
    assert ax.zaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)
    assert ax.zaxis.get_offset_text().get_fontsize() == MATLAB_TICK_LABEL_SIZE


def test_the_axes_named_are_sized_and_the_current_ones_are_not():
    """ax= picks the axes: the other subplot, the current one, keeps matplotlib's sizes."""
    fig = plt.figure()
    upper = fig.add_subplot(2, 1, 1)
    lower = fig.add_subplot(2, 1, 2)
    upper.plot(np.arange(1, 11))
    lower.plot(np.arange(1, 11))
    lower_label_size = lower.xaxis.label.get_fontsize()
    lower_tick_sizes = tick_label_sizes(lower.yaxis)
    kxlabel('time, s', ax=upper)
    assert upper.get_xlabel() == 'time, s'
    assert upper.xaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)
    assert tick_label_sizes(upper.yaxis) == {MATLAB_TICK_LABEL_SIZE}
    assert lower.get_xlabel() == ''
    assert lower.xaxis.label.get_fontsize() == lower_label_size
    assert tick_label_sizes(lower.yaxis) == lower_tick_sizes


def test_a_legend_keeps_its_size():
    """kxlabel sizes the axes' tick labels, axis labels and title, and leaves a legend as it was made."""
    ax = two_line_axes()
    legend = ax.legend(['a', 'b'], fontsize=14)
    kxlabel('time, s')
    assert legend.prop.get_size_in_points() == 14
    assert {text.get_fontsize() for text in legend.get_texts()} == {14}


def test_a_colour_bar_keeps_its_size():
    """A colour bar is an axes of its own, and kxlabel on the image's axes leaves its tick labels as they were."""
    fig = plt.figure()
    ax = fig.add_subplot()
    image = ax.imshow(np.arange(25.0).reshape(5, 5))
    colour_bar = fig.colorbar(image, ax=ax)
    before = tick_label_sizes(colour_bar.ax.yaxis)
    kxlabel('time, s', ax=ax)
    assert tick_label_sizes(colour_bar.ax.yaxis) == before
    assert tick_label_sizes(ax.yaxis) == {MATLAB_TICK_LABEL_SIZE}


def test_grumble_refuses_a_label_that_is_not_a_string():
    """The first argument is the label, a character string."""
    two_line_axes()
    with pytest.raises(ValueError, match='character string'):
        kxlabel(5)


def test_grumble_refuses_a_call_with_no_label():
    """A call with no label is refused by name, before matplotlib sees it."""
    two_line_axes()
    with pytest.raises(ValueError, match='character string'):
        kxlabel()


def test_grumble_refuses_an_ax_that_is_not_an_axes():
    """ax= must be a matplotlib Axes object."""
    with pytest.raises(ValueError, match='Axes object'):
        kxlabel('time, s', ax='axes')


def test_a_stand_in_for_the_axes_is_accepted():
    """An example's test may hand the example a mock for its axes; grumble asks for set_xlabel, not the class."""
    stand_in = mock.MagicMock()
    kxlabel('time, s', ax=stand_in)
    stand_in.set_xlabel.assert_called_once_with('time, s')
