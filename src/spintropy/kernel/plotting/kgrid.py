"""
A replacement for matplotlib's grid command that produces
grey (rather than black-and-transparent) grid lines that are
suitable for publishing.

Syntax:

    kgrid(ax=None)

Parameters:

    ax - optional matplotlib axes object; defaults to
         the current axes (plt.gca())

Outputs:

    draws the box and the grid on the axes, both under the data

Translated from kgrid.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=kgrid.m

"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

# MATLAB's own major grid width in points, which kgrid.m does not change
_GRID_WIDTH = 0.5

# MATLAB's own minor grid defaults, which kgrid.m does not change: colour, alpha and width in points
_MINOR_GRID_COLOUR = (0.129412, 0.129412, 0.129412)
_MINOR_GRID_ALPHA = 0.15
_MINOR_GRID_WIDTH = 0.5


def kgrid(ax: Axes | None = None) -> None:
    """Applies publisher-friendly grid settings to the current or
    specified axes."""

    # Use current axes if none provided
    # DIV: 89d236e4982cf94e1d3be1
    if ax is None:
        ax = plt.gca()

    # Draw the box around the axes
    # DIV: 2b241a32b3dca030909d77
    for spine in ax.spines.values():
        spine.set_visible(True)

    # Major grid: light grey solid lines, half a point wide
    ax.grid(True, which='major', color=(0.85, 0.85, 0.85), linestyle='-', alpha=1.0, linewidth=_GRID_WIDTH)

    # Minor grid: faint dark grey dotted lines, at whatever minor ticks the axis scale draws
    # DIV: b59ef3b9a7400d8ed9d8ad
    ax.grid(
        True,
        which='minor',
        color=_MINOR_GRID_COLOUR,
        linestyle=':',
        alpha=_MINOR_GRID_ALPHA,
        linewidth=_MINOR_GRID_WIDTH,
    )

    # Grid lines and ticks behind the data
    ax.set_axisbelow(True)

    # The box over the grid lines and ticks, and under the data
    # DIV: 70aee5bc5c3446efda7375
    for spine in ax.spines.values():
        spine.set_zorder(0.75)
