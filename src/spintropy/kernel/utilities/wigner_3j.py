"""
Calculates Wigner 3j-symbols. Syntax:

    w = wigner_3j(j1, m1, j2, m2, j3, m3)

If physically inadmissible indices are supplied, a zero is
returned. Order of elements:

                      /j1 j2 j3\\
                      \\m1 m2 m3/

Parameters:

    j1-j3   - integers arranged in the order shown above

    m1-m3   - integers arranged in the order shown above

Outputs:

    w       - the resulting 3j-symbol

Translated from wigner_3j.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=wigner_3j.m

"""

from __future__ import annotations

import numpy as np

from spintropy import clebsch_gordan


def wigner_3j(
    j1: int | float | np.integer | np.floating,
    m1: int | float | np.integer | np.floating,
    j2: int | float | np.integer | np.floating,
    m2: int | float | np.integer | np.floating,
    j3: int | float | np.integer | np.floating,
    m3: int | float | np.integer | np.floating,
) -> float:
    """
    Wigner 3j-symbol.

    Parameters
    ----------
    j1, m1, j2, m2, j3, m3 : int or float
        Angular momentum quantum numbers (integers or
        half-integers) arranged as shown in the docstring.

    Returns
    -------
    w : float
        The Wigner 3j-symbol value.
    """

    # Check consistency
    _grumble(j1, m1, j2, m2, j3, m3)

    # Work in doubles, whatever numeric type arrives here
    j1, m1, j2, m2, j3, m3 = float(j1), float(m1), float(j2), float(m2), float(j3), float(m3)

    # The phase is complex for a non-integer exponent
    exponent = -m3 + j1 + j2
    phase = (-1.0) ** exponent if exponent % 1 == 0 else np.complex128(-1.0) ** exponent

    # Call Clebsch-Gordan coefficients, with a square root that is complex below zero
    w = (phase / np.emath.sqrt(2 * j3 + 1)) * clebsch_gordan(j3, -m3, j1, m1, j2, m2)

    # Narrow to real the complex zero that inadmissible indices leave here
    return w.real if np.iscomplexobj(w) and w.imag == 0 else w


def _grumble(
    j1: int | float | np.integer | np.floating,
    m1: int | float | np.integer | np.floating,
    j2: int | float | np.integer | np.floating,
    m2: int | float | np.integer | np.floating,
    j3: int | float | np.integer | np.floating,
    m3: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for wigner_3j inputs."""
    args = [j1, m1, j2, m2, j3, m3]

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
