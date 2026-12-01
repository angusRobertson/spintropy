"""Contract tests for src/spintropy/kernel/plotting/kzlabel.py.

kzlabel.m labels the z axis and then sets the whole axes' FontSize to 12. On
three-dimensional axes in MATLAB R2025b that one property puts the tick labels
of all three rulers at 12 points, and all three axis labels and the title at
1.1 times that, 13.2 points, replacing whatever size each was given before.
Those sizes were read off the axes in MATLAB after the same calls, in the same
orders, as the tests below make, and they are the numbers asserted.
"""

from __future__ import annotations

from unittest import mock

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from spintropy import ktitle, kxlabel, kylabel, kzlabel  # noqa: E402

# Sizes, in points, that MATLAB gives the tick labels, each axis label and the title after kzlabel.m
MATLAB_TICK_LABEL_SIZE = 12
MATLAB_LABEL_SIZE = 13.2
MATLAB_TITLE_SIZE = 13.2


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def line_3d_axes():
    """Three-dimensional axes of their own figure holding one line, as the MATLAB measurement drew them."""
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot(np.arange(1, 11), np.arange(1, 11), np.arange(1, 11) ** 2)
    return ax


def tick_label_sizes(axis):
    """The sizes of an axis' major tick labels once the figure is drawn, one entry per distinct size."""
    axis.axes.figure.canvas.draw()
    return {label.get_fontsize() for label in axis.get_ticklabels()}


def test_the_label_goes_on_the_current_axes():
    """With no ax=, the label goes on plt.gca(), as MATLAB's goes on gca."""
    ax = line_3d_axes()
    kzlabel('z')
    assert ax.get_zlabel() == 'z'


def test_every_ruler_and_every_label_take_the_axes_font_size():
    """kzlabel alone puts all three rulers at 12 points and all three labels at 13.2."""
    ax = line_3d_axes()
    kzlabel('z')
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        assert tick_label_sizes(axis) == {MATLAB_TICK_LABEL_SIZE}
        assert axis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)
        assert axis.get_offset_text().get_fontsize() == MATLAB_TICK_LABEL_SIZE


@pytest.mark.parametrize('order', ['title first', 'title last'])
def test_the_house_calls_in_either_order_give_the_same_sizes(order):
    """ktitle before or after kxlabel, kylabel and kzlabel: a 13.2-point bold title and 13.2-point labels."""
    ax = line_3d_axes()
    if order == 'title first':
        ktitle('Title')
    kxlabel('x')
    kylabel('y')
    kzlabel('z')
    if order == 'title last':
        ktitle('Title')
    assert ax.title.get_fontsize() == pytest.approx(MATLAB_TITLE_SIZE)
    assert ax.title.get_fontweight() == 'bold'
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        assert axis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)
        assert tick_label_sizes(axis) == {MATLAB_TICK_LABEL_SIZE}


def test_sizes_given_before_are_replaced():
    """A z tick size of 8, a z label of 8 points and a title of 20 points all take kzlabel's sizes."""
    ax = line_3d_axes()
    ax.zaxis.set_tick_params(labelsize=8)
    ax.set_zlabel('manual', fontsize=8)
    ax.set_title('manual', fontsize=20)
    kzlabel('z')
    assert tick_label_sizes(ax.zaxis) == {MATLAB_TICK_LABEL_SIZE}
    assert ax.zaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)
    assert ax.title.get_fontsize() == pytest.approx(MATLAB_TITLE_SIZE)


def test_the_axes_named_are_labelled():
    """ax= picks the axes, when the current axes are other ones."""
    target = line_3d_axes()
    line_3d_axes()
    kzlabel('z', ax=target)
    assert target.get_zlabel() == 'z'
    assert target.zaxis.label.get_fontsize() == pytest.approx(MATLAB_LABEL_SIZE)


def test_grumble_refuses_two_dimensional_axes():
    """Only three-dimensional axes have a z axis to label."""
    fig = plt.figure()
    ax = fig.add_subplot()
    with pytest.raises(ValueError, match='three-dimensional'):
        kzlabel('z', ax=ax)


def test_grumble_refuses_a_label_that_is_not_a_string():
    """The first argument is the label, a character string."""
    line_3d_axes()
    with pytest.raises(ValueError, match='character string'):
        kzlabel(5)


def test_a_stand_in_for_the_axes_is_accepted():
    """An example's test may hand the example a mock for its axes; grumble asks for set_zlabel, not the class."""
    stand_in = mock.MagicMock()
    kzlabel('z', ax=stand_in)
    stand_in.set_zlabel.assert_called_once_with('z')
