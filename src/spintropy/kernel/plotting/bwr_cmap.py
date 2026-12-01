"""
Blue -> White -> Red colour map with 255 points and
white colour corresponding to zero. Syntax:

    cmap = bwr_cmap()

The output is 255x3 RGB array that starts at blue,
goes into white and then into red with a quadratic
bend.

Outputs:

    cmap - colour map as a (255, 3) numpy array

Translated from bwr_cmap.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=bwr_cmap.m

"""

from __future__ import annotations

import numpy as np


def bwr_cmap() -> np.ndarray:
    """Blue-White-Red colour map with 255 points and quadratic contrast.

    Returns
    -------
    cmap : np.ndarray
        A (255, 3) array of RGB values with white at zero,
        blue for negative, and red for positive.
    """

    # Preallocate the map, its columns being red, green and blue
    cmap = np.zeros((255, 3))

    # Rise from blue to white
    cmap[0:128, 0] = np.linspace(0, 1, 128)
    cmap[0:128, 1] = np.linspace(0, 1, 128)
    cmap[0:128, 2] = 1

    # Rise from white to red
    cmap[127:255, 0] = 1
    cmap[127:255, 1] = np.linspace(1, 0, 128)
    cmap[127:255, 2] = np.linspace(1, 0, 128)

    # Improve contrast
    cmap = cmap**2

    return cmap


# The worst thing I can be is the same as everybody
# else. I hate that.
#
# Arnold Schwarzenegger
