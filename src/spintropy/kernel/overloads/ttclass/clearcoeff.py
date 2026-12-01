"""
Absorbs physical coefficients into tensor train cores without
changing the value represented by the tensor train. Syntax:

    tt = clearcoeff(tt)

Parameters:

    tt - tensor train object

Outputs:

    tt - tensor train object with each coefficient distributed
         into its cores and the coefficient array set to one

Translated from @ttclass/clearcoeff.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/clearcoeff.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import copy

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def clearcoeff(tt: TtClass) -> TtClass:
    """Absorb coefficients into the cores.

    Distributes each train's coefficient evenly across its
    cores so that coeff becomes 1 for every train. The
    represented matrix value is unchanged.

    Parameters
    ----------
    tt : TtClass
        A tensor train object.

    Returns
    -------
    TtClass
        The tensor train with unit coefficients.
    """
    tt = copy.deepcopy(tt)

    # Get the number of cores and trains
    ncores = len(tt.cores)
    ntrains = len(tt.cores[0]) if ncores > 0 else 0

    # Loop over the trains in the buffer
    for n in range(ntrains):
        # A root of a negative real coefficient is complex
        coeff = tt.coeff[n]
        if np.isrealobj(coeff) and coeff < 0 and ncores > 1:
            coeff = np.complex128(coeff)

        # Scale the coefficient
        A = coeff ** (1.0 / ncores)

        # Apply it to cores
        for k in range(ncores):
            tt.cores[k][n] = A * tt.cores[k][n]

        # Erase the coefficient
        tt.coeff[n] = 1.0

    return tt
