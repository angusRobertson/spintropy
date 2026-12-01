"""
Returns the bond dimensions of a tensor train. Syntax:

    ttranks = ranks(ttrain)

Parameters:

    ttrain  - a tensor train object

Outputs:

    ttranks - (ncores+1) by (ntrains) array; the
              first and the last elements for each
              train are 1

Translated from @ttclass/ranks.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/ranks.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def ranks(ttrain: TtClass) -> np.ndarray:
    """Return the bond dimensions of the tensor train.

    Parameters
    ----------
    ttrain : TtClass
        A tensor train object.

    Returns
    -------
    np.ndarray
        Array of shape (ncores+1, ntrains) with bond dimensions.
    """
    ncores = len(ttrain.cores)
    ntrains = len(ttrain.cores[0]) if ncores > 0 else 0
    ttranks = np.zeros((ncores + 1, ntrains), dtype=int)

    for n in range(ntrains):
        for k in range(ncores):
            ttranks[k, n] = ttrain.cores[k][n].shape[0]
        ttranks[ncores, n] = ttrain.cores[ncores - 1][n].shape[3]

    return ttranks
