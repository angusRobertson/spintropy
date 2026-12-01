"""Contract tests for src/spintropy/kernel/plotting/ktitle.py.

ktitle.m draws a bold title and sets no size, so MATLAB R2025b draws it at the
axes' FontSize times 1.1: 11 points on axes at the default 10-point FontSize,
13.2 points once kxlabel, kylabel or kzlabel has set the FontSize to 12, and
15.4 points on axes whose FontSize is 14. A kxlabel, kylabel or kzlabel made
after ktitle sets the FontSize too, and the title follows it to 13.2 points.
Those sizes were read off the axes in MATLAB after the same calls, in the same
orders, as the tests below make, and they are the numbers asserted. The port
reads the axes' font size off their x tick labels, the texts the axes'
FontSize sizes directly.
"""

from __future__ import annotations

from unittest import mock

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from spintropy import ktitle, kxlabel, kylabel  # noqa: E402

# Title sizes, in points, that MATLAB gives ktitle.m's title: on default axes, after a label helper, at FontSize 14
MATLAB_DEFAULT_TITLE_SIZE = 11
MATLAB_HOUSE_TITLE_SIZE = 13.2
MATLAB_FONT_SIZE_14_TITLE_SIZE = 15.4

# matplotlib's own default text and tick label sizes, which give the 10-point font MATLAB's axes default to
MATPLOTLIB_DEFAULT_SIZES = {'font.size': 10.0, 'xtick.labelsize': 'medium', 'ytick.labelsize': 'medium'}


@pytest.fixture(autouse=True)
def close_figures():
    """Leave no figure open; matplotlib warns after twenty."""
    yield
    plt.close('all')


def two_line_axes():
    """An axes of its own figure holding two lines, as the MATLAB measurement drew them."""
    fig = plt.figure()
    ax = fig.add_subplot()
    ax.plot(np.arange(1, 11))
    ax.plot(np.arange(2, 12))
    return ax


def test_the_title_is_the_string_itself_in_bold_on_the_current_axes():
    """With no ax=, the title goes on plt.gca(), its text as given, in bold."""
    ax = two_line_axes()
    ktitle('spin coherence')
    assert ax.get_title() == 'spin coherence'
    assert ax.title.get_fontweight() == 'bold'


def test_on_default_axes_the_title_is_eleven_points():
    """Axes at matplotlib's default 10-point tick labels give the title 1.1 times 10 points."""
    with matplotlib.rc_context(MATPLOTLIB_DEFAULT_SIZES):
        ax = two_line_axes()
        ktitle('Title')
    assert ax.title.get_fontsize() == pytest.approx(MATLAB_DEFAULT_TITLE_SIZE)


@pytest.mark.parametrize('helper', [kxlabel, kylabel])
def test_after_a_label_helper_the_title_is_one_point_one_times_twelve(helper):
    """A title made after kxlabel or kylabel takes 13.2 points."""
    ax = two_line_axes()
    helper('label')
    ktitle('Title')
    assert ax.title.get_fontsize() == pytest.approx(MATLAB_HOUSE_TITLE_SIZE)


def test_a_label_helper_after_it_sets_the_title_to_one_point_one_times_twelve():
    """kxlabel after ktitle resizes the title to 13.2 points, as the axes' FontSize carries it."""
    with matplotlib.rc_context(MATPLOTLIB_DEFAULT_SIZES):
        ax = two_line_axes()
        ktitle('Title')
    assert ax.title.get_fontsize() == pytest.approx(MATLAB_DEFAULT_TITLE_SIZE)
    kxlabel('time, s')
    assert ax.title.get_fontsize() == pytest.approx(MATLAB_HOUSE_TITLE_SIZE)
    assert ax.title.get_fontweight() == 'bold'


def test_the_title_follows_the_font_size_of_the_axes():
    """Axes whose tick labels are 14 points, MATLAB's FontSize 14, give the title 15.4 points."""
    ax = two_line_axes()
    ax.tick_params(axis='both', which='both', labelsize=14)
    ktitle('Title')
    assert ax.title.get_fontsize() == pytest.approx(MATLAB_FONT_SIZE_14_TITLE_SIZE)


def test_the_axes_named_take_the_title():
    """ax= picks the axes, and their font size, when the current axes are other ones."""
    target = two_line_axes()
    kxlabel('time, s', ax=target)
    current = two_line_axes()
    ktitle('Title', ax=target)
    assert target.get_title() == 'Title'
    assert target.title.get_fontsize() == pytest.approx(MATLAB_HOUSE_TITLE_SIZE)
    assert current.get_title() == ''


def test_grumble_refuses_a_title_that_is_not_a_string():
    """x must be a character string, as ktitle.m's grumble demands."""
    two_line_axes()
    with pytest.raises(ValueError, match='character string'):
        ktitle(5)


def test_grumble_refuses_an_ax_that_is_not_an_axes():
    """ax= must be a matplotlib Axes object."""
    with pytest.raises(ValueError, match='Axes object'):
        ktitle('Title', ax='axes')


def test_a_stand_in_for_the_axes_is_accepted():
    """An example's test may hand the example a mock for its axes; grumble asks for set_title, not the class."""
    stand_in = mock.MagicMock()
    ktitle('Title', ax=stand_in)
    assert stand_in.set_title.call_args.args == ('Title',)
