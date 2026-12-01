"""Contract tests for src/spintropy/kernel/plotting/kylabel.py.

kylabel.m labels the y axis and then sets the whole axes' FontSize to 12. In
MATLAB R2025b that one property puts every tick label of the axes, and the
exponent label of each axis, at 12 points, and every axis label and the title
at 1.1 times that, 13.2 points, replacing whatever size each was given before,
the size passed to kylabel itself among them. Those sizes were read off the
axes in MATLAB after the same calls, in the same orders, as the tests below
make, and they are the numbers asserted.
"""

from __future__ import annotations

from unittest import mock

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from spintropy import kylabel, ktitle  # noqa: E402

# Sizes, in points, that MATLAB gives the tick labels, each axis label and the title after kylabel.m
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


def tick_label_sizes(axis):
    """The sizes of an axis' major tick labels once the figure is drawn, one entry per distinct size."""
    axis.axes.figure.canvas.draw()
    return {label.get_fontsize() for label in axis.get_ticklabels()}


def test_the_label_goes_on_the_current_axes():
    """With no ax=, the label goes on plt.gca(), as MATLAB's goes on gca."""
    ax = two_line_axes()
    kylabel('signal')
    assert ax.get_ylabel() == 'signal'


def test_every_tick_label_of_the_axes_is_twelve_points():
    """MATLAB's axes FontSize sizes both rulers, so the x tick labels are 12 points too."""
    ax = two_line_axes()
    kylabel('signal')
    assert tick_label_sizes(ax.xaxis) == {MATLAB_TICK_LABEL_SIZE}
    assert tick_label_sizes(ax.yaxis) == {MATLAB_TICK_LABEL_SIZE}


def test_the_offset_text_of_each_axis_is_twelve_points():
    """MATLAB draws an axis' exponent label at its tick labels' size."""
    fig = plt.figure()
    ax = fig.add_subplot()
    ax.plot(np.arange(1, 11) * 1e6, np.arange(1, 11) * 1e-6)
    kylabel('signal')
    fig.canvas.draw()
    assert ax.xaxis.get_offset_text().get_text() != ''
    assert ax.yaxis.get_offset_text().get_text() != ''
    assert ax.xaxis.get_offset_text().get_fontsize() == MATLAB_TICK_LABEL_SIZE
    assert ax.yaxis.get_offset_text().get_fontsize() == MATLAB_TICK_LABEL_SIZE


def test_a_plain_x_label_made_before_or_after_is_one_point_one_times_twelve():
    """A plain x label set before kylabel takes 13.2 points, and so does one set after it."""
    ax = two_line_axes()
    ax.set_xlabel('plain')
    kylabel('signal')
    assert ax.xaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)
    assert ax.yaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)
    other = two_line_axes()
    kylabel('signal')
    other.set_xlabel('plain')
    assert other.xaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)


@pytest.mark.parametrize('make_title', ['plain', 'ktitle'])
def test_a_title_made_before_is_one_point_one_times_twelve(make_title):
    """A title that exists when kylabel runs, plain or bold, takes 13.2 points, and keeps its weight."""
    ax = two_line_axes()
    if make_title == 'plain':
        ax.set_title('plain')
    else:
        ktitle('Title')
    weight = ax.title.get_fontweight()
    kylabel('signal')
    assert ax.title.get_fontsize() == pytest.approx(MATLAB_TITLE_SIZE)
    assert ax.title.get_fontweight() == weight


def test_sizes_given_before_are_replaced():
    """An x tick size of 8, an x label of 8 points and a title of 20 points all take kylabel's sizes."""
    ax = two_line_axes()
    ax.xaxis.set_tick_params(labelsize=8)
    ax.set_xlabel('manual', fontsize=8)
    ax.set_title('manual', fontsize=20)
    kylabel('signal')
    assert tick_label_sizes(ax.xaxis) == {MATLAB_TICK_LABEL_SIZE}
    assert ax.xaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)
    assert ax.title.get_fontsize() == pytest.approx(MATLAB_TITLE_SIZE)


def test_a_size_passed_to_kylabel_is_replaced():
    """kylabel('y','FontSize',8) still ends at 13.2 points: the axes' FontSize is set after the label."""
    ax = two_line_axes()
    kylabel('signal', fontsize=8)
    assert ax.yaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)


def test_three_dimensional_axes_size_the_z_axis_too():
    """On 3-D axes the z ruler and the z label take the axes' FontSize as well."""
    ax = two_line_axes(projection='3d')
    kylabel('y')
    assert tick_label_sizes(ax.zaxis) == {MATLAB_TICK_LABEL_SIZE}
    assert ax.zaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)


def test_the_axes_named_are_sized_and_the_current_ones_are_not():
    """ax= picks the axes: the other subplot, the current one, keeps matplotlib's sizes."""
    fig = plt.figure()
    upper = fig.add_subplot(2, 1, 1)
    lower = fig.add_subplot(2, 1, 2)
    upper.plot(np.arange(1, 11))
    lower.plot(np.arange(1, 11))
    lower_label_size = lower.yaxis.label.get_fontsize()
    lower_tick_sizes = tick_label_sizes(lower.xaxis)
    kylabel('signal', ax=upper)
    assert upper.get_ylabel() == 'signal'
    assert upper.yaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)
    assert tick_label_sizes(upper.xaxis) == {MATLAB_TICK_LABEL_SIZE}
    assert lower.get_ylabel() == ''
    assert lower.yaxis.label.get_fontsize() == lower_label_size
    assert tick_label_sizes(lower.xaxis) == lower_tick_sizes


def test_grumble_refuses_a_label_that_is_not_a_string():
    """The first argument is the label, a character string."""
    two_line_axes()
    with pytest.raises(ValueError, match='character string'):
        kylabel(5)


def test_grumble_refuses_a_call_with_no_label():
    """A call with no label is refused by name, before matplotlib sees it."""
    two_line_axes()
    with pytest.raises(ValueError, match='character string'):
        kylabel()


def test_grumble_refuses_an_ax_that_is_not_an_axes():
    """ax= must be a matplotlib Axes object."""
    with pytest.raises(ValueError, match='Axes object'):
        kylabel('signal', ax='axes')


def test_a_stand_in_for_the_axes_is_accepted():
    """An example's test may hand the example a mock for its axes; grumble asks for set_ylabel, not the class."""
    stand_in = mock.MagicMock()
    kylabel('signal', ax=stand_in)
    stand_in.set_ylabel.assert_called_once_with('signal')
