"""
House style settings for matplotlib figures; a product
of much experience with academic publication aesthetics.

Labels the z axis of three-dimensional axes, and gives the axes a
12-point font: the tick labels and the offset text of every axis
at 12 points, and every axis label and the title at 1.1 times that,
13.2 points, whatever size each had before, the size the arguments
ask for the label among them. A legend klegend sized from the
axes' font is made again at 0.9 times the new size; a legend or a
colour bar whose size was set keeps it.

Syntax:

    kzlabel(*args, ax=None, **kwargs)

Parameters:

    *args    - same arguments as those accepted by matplotlib's
               zlabel function, the first of them the label, a
               character string

    ax       - optional matplotlib 3D axes object; defaults to
               the current axes (plt.gca())

    **kwargs - additional keyword arguments passed to set_zlabel

Outputs:

    creates or updates the current axis system

Translated from kzlabel.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kzlabel.m

"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.legend import Legend
from mpl_toolkits.mplot3d import Axes3D

from spintropy.kernel.plotting.klegend import _AUTOMATIC_SIZE_CALL, klegend

# Font size the house style gives the axes, in points
_FONT_SIZE = 12

# Multiples of the axes' font size at which each axis label and the title are drawn
_LABEL_FONT_SIZE_MULTIPLIER = 1.1
_TITLE_FONT_SIZE_MULTIPLIER = 1.1


def kzlabel(*args, ax: Axes | None = None, **kwargs) -> None:
    """Labels the z axis and gives the axes the house font size."""

    # Use current axes if none provided
    if ax is None:
        ax = plt.gca()

    # Check consistency
    _grumble(args, ax)

    # Display the label
    # DIV: 7c05fa2eb9d316480ae5c2
    ax.set_zlabel(*args, **kwargs)

    # Publication-size text throughout the axes
    # DIV: d7739c9770e05bbf79d36e
    _set_font_size(ax, _FONT_SIZE)


def _set_font_size(ax: Axes, font_size: int | float) -> None:
    """Sizes the texts of an axes from one font size: the tick labels
    and the offset texts at that size, the axis labels and the title
    at 1.1 times it."""

    # Every axis of the axes, the z axis among them in three dimensions
    axis_list: list[Axis] = [ax.xaxis, ax.yaxis]
    if isinstance(ax, Axes3D):
        axis_list.append(ax.zaxis)

    # Each axis' tick labels and offset text at the size, and its label at 1.1 times it
    for axis in axis_list:
        axis.set_tick_params(which='both', labelsize=font_size)
        axis.offsetText.set_fontsize(font_size)
        axis.label.set_fontsize(_LABEL_FONT_SIZE_MULTIPLIER * font_size)

    # The title at 1.1 times the size, while a legend or a colour bar keeps its own
    # DIV: 788ee2b31c727b04e36a09
    ax.title.set_fontsize(_TITLE_FONT_SIZE_MULTIPLIER * font_size)

    # A legend klegend sized from another font size of the axes is made again from its own call, at this one
    # DIV: 50beb64ea2ce06ebf2c64e
    legend = ax.get_legend()
    if isinstance(legend, Legend) and hasattr(legend, _AUTOMATIC_SIZE_CALL):
        legend_args, legend_kwargs, sized_from = getattr(legend, _AUTOMATIC_SIZE_CALL)
        if sized_from != font_size:
            new_legend = klegend(*legend_args, ax=ax, **legend_kwargs)
            new_legend.set_visible(legend.get_visible())


def _grumble(args: tuple, ax: Axes) -> None:
    """Input validation for kzlabel."""

    if (len(args) == 0) or (not isinstance(args[0], str)):
        raise ValueError('the first argument must be the label, a character string.')
    # DIV: b2604b205a7f9e00bc64e4
    if not hasattr(ax, 'set_zlabel'):
        raise ValueError('ax must be a three-dimensional matplotlib Axes object.')
