"""
Returns True for polyadics that represent a matrix with a
zero dimension. Syntax:

    answer = isempty(p)

Parameters:

    p      - a Polyadic object

Outputs:

    answer - a boolean value

Translated from @polyadic/isempty.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/isempty.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spintropy import Polyadic


def isempty(p: Polyadic) -> bool:
    """Check whether the polyadic represents an empty matrix.

    Parameters
    ----------
    p : Polyadic
        A Polyadic object.

    Returns
    -------
    bool
        True if any dimension is zero.
    """
    from spintropy.kernel.overloads.polyadic.size import size as psize

    s = psize(p)
    return s[0] == 0 or s[1] == 0
