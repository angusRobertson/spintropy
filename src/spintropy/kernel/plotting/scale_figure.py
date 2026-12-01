"""
Scales the current figure from the default size by the factors
provided by the user. Syntax:

    scale_figure(by)

Parameters:

    by     - two-element array of scaling factors,
             format: [width, height]

The default size is the one kfigure gives a new figure, MATLAB's
default figure of 560 by 420 pixels at the 99 pixels per inch MATLAB
reports, 5.66 by 4.24 inches.

Translated from scale_figure.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=scale_figure.m

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

# MATLAB's default figure as kfigure sets it, in pixels, and the pixels per inch MATLAB reports for its display
# DIV: 2571c5464060c77ec8a8cd
_MATLAB_FIGURE_PIXELS = (560.0, 420.0)
_MATLAB_PIXELS_PER_INCH = 99.0

# MATLAB's default figure, in inches, which kfigure gives a new figure and from which figures are scaled
_MATLAB_FIGURE_INCHES = (
    _MATLAB_FIGURE_PIXELS[0] / _MATLAB_PIXELS_PER_INCH,
    _MATLAB_FIGURE_PIXELS[1] / _MATLAB_PIXELS_PER_INCH,
)


def scale_figure(by: np.ndarray) -> None:
    """Scales the current figure from the default size by the factors
    provided by the user.

    Parameters
    ----------
    by : np.ndarray
        Two-element array of scaling factors, format: [width, height].
    """
    # Check consistency
    _grumble(by)

    # Get current figure
    fig = plt.gcf()

    # Get default figure size (inches)
    default_size = _MATLAB_FIGURE_INCHES

    # Scale the figure
    new_size = [by[0] * default_size[0], by[1] * default_size[1]]
    fig.set_size_inches(new_size)


def _grumble(by: np.ndarray) -> None:
    """Consistency enforcement."""
    # DIV: 27c74e022cae7c9e494b48
    by = np.asarray(by)
    if (
        (not np.issubdtype(by.dtype, np.number))
        or (not np.isrealobj(by))
        or (by.ndim != 1)
        or (by.size != 2)
        or np.any(by <= 0)
    ):
        raise ValueError('the argument must be a 1D array with two positive real elements.')
