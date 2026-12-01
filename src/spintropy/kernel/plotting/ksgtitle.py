"""
House style settings for matplotlib figures; a product
of much experience with academic publication aesthetics.

Syntax:

    ksgtitle(x, fig=None)

Parameters:

    x   - a character string

    fig - optional matplotlib figure object; defaults to
          the current figure (plt.gcf())

Outputs:

    creates or updates the overall title of the current
    grid of plots (suptitle)

Translated from ksgtitle.m

MATLAB implementation author(s):

    a.acharya@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ksgtitle.m

"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def ksgtitle(x: str, fig: Figure | None = None) -> None:
    """Sets a bold super-title on the current or specified
    figure."""

    # Check consistency
    _grumble(x)

    # Use current figure if none provided
    if fig is None:
        fig = plt.gcf()

    # Bold super-title
    # DIV: 4a7e2f88b105c96d3e14fa
    fig.suptitle(x, fontweight='bold')


def _grumble(x: str) -> None:
    """Input validation for ksgtitle."""

    if not isinstance(x, str):
        raise ValueError('x must be a character string.')
