"""
Kronecker symbol. Syntax:

    d = krondelta(a, b)

Parameters:

    a  - an integer number

    b  - an integer number

Outputs:

    d  - a logical number

Translated from krondelta.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=krondelta.m

"""

from __future__ import annotations

import numpy as np


def krondelta(a: int | np.integer, b: int | np.integer) -> bool:
    """Kronecker delta: returns True if a == b, else False.

    Parameters
    ----------
    a : int
        A real integer scalar.

    b : int
        A real integer scalar.

    Returns
    -------
    d : bool
        True if a == b, False otherwise.
    """

    # Check consistency
    _grumble(a, b)

    # Compute the answer
    if a == b:
        d = True
    else:
        d = False

    return d


def _grumble(a: int | np.integer, b: int | np.integer) -> None:
    """Consistency enforcement for krondelta function inputs."""

    # Both inputs must be real integer scalars
    if not isinstance(a, (int, float, np.integer, np.floating)):
        raise ValueError('a and b must be real integer scalars.')
    if not isinstance(b, (int, float, np.integer, np.floating)):
        raise ValueError('a and b must be real integer scalars.')
    if np.iscomplex(a) or np.iscomplex(b):
        raise ValueError('a and b must be real integer scalars.')
    if not np.isscalar(a) or not np.isscalar(b):
        raise ValueError('a and b must be real integer scalars.')
    if a != int(a) or b != int(b):
        raise ValueError('a and b must be real integer scalars.')
