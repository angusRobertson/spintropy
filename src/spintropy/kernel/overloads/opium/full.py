"""
Converts an Opium object into the full scaled unit matrix
that it represents. Syntax:

    M = full(M)

Parameters:

    M - an Opium object

Outputs:

    M - a full scaled unit matrix
        of appropriate dimension

Translated from @opium/full.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=opium/full.m

"""

from __future__ import annotations

import numpy as np

from spintropy import Opium


def full(m: Opium) -> np.ndarray:
    """Convert an Opium object to a dense NumPy array.

    Parameters
    ----------
    m : Opium
        An Opium object representing ``coeff * I(dim)``.

    Returns
    -------
    np.ndarray
        A dense matrix equal to ``coeff * eye(dim)``.
    """

    if not isinstance(m, Opium):
        raise ValueError('input must be an Opium object.')

    # Make a scaled unit matrix
    return m.coeff * np.eye(m.dim)
