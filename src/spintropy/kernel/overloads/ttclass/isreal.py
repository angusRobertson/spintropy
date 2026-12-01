"""
Returns True for real-valued tensor train objects. Syntax:

    answer = isreal(tt)

Parameters:

    tt - tensor train object

Outputs:

    answer - logical True when all coefficients and core
             elements of the tensor train are real

Translated from @ttclass/isreal.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/isreal.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def isreal(tt: TtClass) -> bool:
    """Return True if the tensor train is entirely real-valued."""
    from spintropy import TtClass

    if not isinstance(tt, TtClass):
        raise ValueError('input is not a TtClass.')

    # Check coefficients first
    if not np.all(np.isreal(tt.coeff)):
        return False

    # Check all cores
    for n in range(tt.ntrains):
        for k in range(tt.ncores):
            if not np.isrealobj(tt.cores[k][n]):
                return False

    return True
