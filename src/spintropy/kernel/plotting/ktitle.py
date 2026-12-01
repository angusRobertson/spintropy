"""
House style settings for matplotlib figures; a product
of much experience with academic publication aesthetics.

Gives the axes a bold title at 1.1 times their font size, the size
the tick labels of their x axis carry: 13.2 points once kxlabel,
kylabel or kzlabel has given the axes a 12-point font, and 11 points
at matplotlib's default 10-point tick labels. A kxlabel, kylabel or
kzlabel called after it sets the title to 13.2 points.

Syntax:

    ktitle(x, ax=None)

Parameters:

    x  - a character string

    ax - optional matplotlib axes object; defaults to
         the current axes (plt.gca())

Outputs:

    creates or updates the title in the current axis system

Translated from ktitle.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ktitle.m

"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties

# Multiple of the axes' font size at which the title is drawn
_TITLE_FONT_SIZE_MULTIPLIER = 1.1


def ktitle(x: str, ax: Axes | None = None) -> None:
    """Sets a bold title on the current or specified axes."""

    # Use current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Check consistency
    _grumble(x, ax)

    # The font size of the axes, which the tick labels of the x axis carry
    # DIV: 2eb2ab77860969d463dcbe
    tick_label_size = ax.xaxis.get_tick_params(which='major').get('labelsize', mpl.rcParams['xtick.labelsize'])
    font_size = FontProperties(size=tick_label_size).get_size_in_points()

    # Bold title at 1.1 times that
    # DIV: b3d90a1c6e4f27385ba0d1
    ax.set_title(x, fontweight='bold', fontsize=_TITLE_FONT_SIZE_MULTIPLIER * font_size)


def _grumble(x: str, ax: Axes) -> None:
    """Input validation for ktitle."""

    if not isinstance(x, str):
        raise ValueError('x must be a character string.')
    if not hasattr(ax, 'set_title'):
        raise ValueError('ax must be a matplotlib Axes object.')
