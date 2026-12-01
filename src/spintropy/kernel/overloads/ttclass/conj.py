"""
Conjugates all core elements and coefficients of a tensor
train object. Syntax:

    tt = conj(tt)

Parameters:

    tt - tensor train object

Outputs:

    tt - tensor train object with complex-conjugated cores
         and coefficients

Translated from @ttclass/conj.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/conj.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy

if TYPE_CHECKING:
    from spintropy import TtClass


def conj(tt: TtClass) -> TtClass:
    """Conjugate all elements of the tensor train.

    Parameters
    ----------
    tt : TtClass
        A tensor train object.

    Returns
    -------
    TtClass
        The conjugated tensor train.
    """
    tt = copy.deepcopy(tt)

    # Conjugate the cores
    for n in range(tt.ntrains):
        for k in range(tt.ncores):
            tt.cores[k][n] = np.conj(tt.cores[k][n])

    # Conjugate the coefficients
    tt.coeff = np.conj(tt.coeff)

    return tt
