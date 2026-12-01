"""
Number of elements in the matrix represented by a tensor train.
Syntax:

    n = numel(tt)

Parameters:

    tt - tensor train object

Outputs:

    n  - an integer

Note: for large spin systems, the result may be too large
      to be represented exactly as a double.

Translated from @ttclass/numel.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/numel.m

"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spintropy import TtClass

# The bound up to which a double holds every integer exactly
_FLINTMAX = 2.0**53


def numel(tt: TtClass) -> float:
    """Return the number of elements in the represented matrix.

    Parameters
    ----------
    tt : TtClass
        A tensor train object.

    Returns
    -------
    float
        The total number of elements, a whole number held in a
        double, exact because counts above flintmax are refused.
    """
    from spintropy import TtClass
    from spintropy.kernel.overloads.ttclass.sizes import sizes

    # Check consistency
    if not isinstance(tt, TtClass):
        raise ValueError('this function only applies to tensor trains.')

    # Compute the number of elements exactly
    # KEEP: 469f86a3a8baeb48549757
    n = math.prod(sizes(tt).ravel().tolist())

    # Check for overflow
    if n > _FLINTMAX:
        raise ValueError("the number of elements exceeds Matlab's flintmax.")

    # Return a double
    return float(n)
