"""
House style settings for matplotlib figures; a product
of much experience with academic publication aesthetics.

Draws the legend at 0.9 times the font size of its axes, the size
the tick labels of their x axis carry: 9 points at matplotlib's
default 10-point tick labels, and 10.8 points once kxlabel, kylabel
or kzlabel has given the axes a 12-point font. A legend made before
that helper is made again by it, with the same arguments and entries,
at the new size. A font size the caller passes, with fontsize or prop,
is kept.

Syntax:

    leg_obj = klegend(*args, ax=None, **kwargs)

Parameters:

    *args   - same arguments as those accepted by matplotlib's
              legend function

    ax      - optional matplotlib axes object; defaults to
              the current axes (plt.gca())

    **kwargs - additional keyword arguments passed to legend;
               with no loc, the legend goes inside the top
               right corner of a 2-D axes, and outside the
               top right corner of a 3-D one

Outputs:

    leg_obj - matplotlib figure legend object

Translated from klegend.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=klegend.m

"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend

# Multiple of the axes' font size at which the legend is drawn
_LEGEND_FONT_SIZE_MULTIPLIER = 0.9

# Attribute of a legend sized from its axes' font, holding the arguments that made it
_AUTOMATIC_SIZE_CALL = '_spintropy_klegend_call'


def klegend(*args, ax: Axes | None = None, **kwargs) -> Legend:
    """Creates a publication-quality legend with a translucent
    background."""

    # Use current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Check consistency
    _grumble(ax)

    # The call as made, its entries fixed now where the axes choose them, so that it can be made again
    # DIV: 50beb64ea2ce06ebf2c64e
    automatic_size = (kwargs.get('fontsize') is None) and (kwargs.get('prop') is None)
    call_args = args
    if automatic_size and (not args) and ('handles' not in kwargs) and ('labels' not in kwargs):
        call_args = tuple(ax.get_legend_handles_labels(kwargs.get('handler_map')))
    call_kwargs = dict(kwargs)

    # A legend whose location the caller does not name goes to the top right
    # KEEP: 1b2afa8a9191b1fc9b479c
    if kwargs.get('loc') is None:
        # Outside the top right corner of a 3-D axes
        if ax.name == '3d':
            kwargs = {'bbox_to_anchor': (1.0, 1.0), **kwargs, 'loc': 'upper left'}

        # Inside the top right corner of a 2-D axes
        else:
            kwargs = {**kwargs, 'loc': 'upper right'}

    # A legend whose size the caller does not set takes 0.9 times the axes' font size, which the x tick labels carry
    # DIV: 50beb64ea2ce06ebf2c64e
    axes_font_size = None
    if automatic_size:
        tick_label_size = ax.xaxis.get_tick_params(which='major').get('labelsize', mpl.rcParams['xtick.labelsize'])
        axes_font_size = FontProperties(size=tick_label_size).get_size_in_points()
        kwargs = {**kwargs, 'fontsize': _LEGEND_FONT_SIZE_MULTIPLIER * axes_font_size}

    # Display the legend with a 10-point icon column
    # DIV: 3637cd46c10fbd57af80c3
    fontsize = FontProperties(size=kwargs.get('fontsize', plt.rcParams['legend.fontsize'])).get_size_in_points()
    leg_obj = ax.legend(*args, **{**kwargs, 'handlelength': 10 / fontsize})

    # Make legend box translucent
    frame = leg_obj.get_frame()
    # KEEP: 03e92ff37c4aa90e6320da
    frame.set_alpha(None)
    frame.set_facecolor((0.784, 0.784, 0.784, 0.25))
    frame.set_edgecolor((0.784, 0.784, 0.784, 0.25))

    # A legend sized from the axes' font keeps its call and that font size, for a label helper that changes it
    # DIV: 50beb64ea2ce06ebf2c64e
    if automatic_size:
        setattr(leg_obj, _AUTOMATIC_SIZE_CALL, (call_args, call_kwargs, axes_font_size))

    return leg_obj


def _grumble(ax: Axes) -> None:
    """Input validation for klegend."""

    if not hasattr(ax, 'legend'):
        raise ValueError('ax must be a matplotlib Axes object.')
