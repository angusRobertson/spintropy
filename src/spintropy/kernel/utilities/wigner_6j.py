"""
Wigner 6j-symbols. Syntax:

    w = wigner_6j(j1, j2, j3, j4, j5, j6)

If physically inadmissible indices are supplied, a zero is
returned. Order of elements:

                    / j1 j2 j3 \\
                    \\ j4 j5 j6 /

Parameters:

    j1-j6   - integers arranged in the order shown above

Outputs:

    w       - the resulting 6j-symbol

Translated from wigner_6j.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=wigner_6j.m

"""

from __future__ import annotations

import numpy as np

from spintropy import wigner_3j


def wigner_6j(
    j1: int | float | np.integer | np.floating,
    j2: int | float | np.integer | np.floating,
    j3: int | float | np.integer | np.floating,
    j4: int | float | np.integer | np.floating,
    j5: int | float | np.integer | np.floating,
    j6: int | float | np.integer | np.floating,
) -> float:
    """
    Wigner 6j-symbol.

    Parameters
    ----------
    j1, j2, j3, j4, j5, j6 : int or float
        Angular momentum quantum numbers (integers or
        half-integers) arranged as shown in the docstring.

    Returns
    -------
    w : float
        The Wigner 6j-symbol value.
    """

    # Check consistency
    _grumble(j1, j2, j3, j4, j5, j6)

    # Start from zero
    w = 0.0

    # Use the definition
    for m1 in np.arange(-j1, j1 + 1):
        for m2 in np.arange(-j2, j2 + 1):
            for m3 in np.arange(-j3, j3 + 1):
                for m4 in np.arange(-j4, j4 + 1):
                    for m5 in np.arange(-j5, j5 + 1):
                        for m6 in np.arange(-j6, j6 + 1):
                            # Get the power index for -1
                            power_of_minus = (j1 - m1) + (j2 - m2) + (j3 - m3) + (j4 - m4) + (j5 - m5) + (j6 - m6)

                            # Get the screen
                            screen = (
                                (m1 + m2 - m3 == 0)
                                and (-m1 + m5 + m6 == 0)
                                and (m4 - m5 + m3 == 0)
                                and (-m4 - m2 - m6 == 0)
                            )

                            # Add to the total
                            if screen:
                                w += (
                                    ((-1) ** power_of_minus)
                                    * wigner_3j(j1, m1, j2, m2, j3, -m3)
                                    * wigner_3j(j1, -m1, j5, m5, j6, m6)
                                    * wigner_3j(j4, m4, j5, -m5, j3, m3)
                                    * wigner_3j(j4, -m4, j2, -m2, j6, -m6)
                                )

    return w


def _grumble(
    j1: int | float | np.integer | np.floating,
    j2: int | float | np.integer | np.floating,
    j3: int | float | np.integer | np.floating,
    j4: int | float | np.integer | np.floating,
    j5: int | float | np.integer | np.floating,
    j6: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for wigner_6j inputs."""
    args = [j1, j2, j3, j4, j5, j6]

    for arg in args:
        if not isinstance(arg, (int, float, np.integer, np.floating)):
            raise ValueError('all arguments must be numeric.')

    for arg in args:
        if np.iscomplex(arg):
            raise ValueError('all arguments must be real.')

    for arg in args:
        if not np.isscalar(arg):
            raise ValueError('all arguments must have one element.')

    for arg in args:
        if (2 * arg + 1) % 1 != 0:
            raise ValueError('all arguments must be integer or half-integer.')
