"""
Applies a bit-revert permutation to a tensor train operator by
reversing the core order and swapping bond indices. Syntax:

    tt = revert(tt)

Parameters:

    tt - tensor train operator

Outputs:

    tt - tensor train operator with reversed core order

Translated from @ttclass/revert.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/revert.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy

if TYPE_CHECKING:
    from spintropy import TtClass


def revert(tt: TtClass) -> TtClass:
    """Apply bit-reversal permutation to a tensor train.

    Swaps the bond indices of all cores and reverses the
    ordering of cores in the train.

    Parameters
    ----------
    tt : TtClass
        A tensor train object.

    Returns
    -------
    TtClass
        The bit-reverted tensor train.
    """
    tt = copy.deepcopy(tt)

    # Read sizes and ranks
    ncores = len(tt.cores)
    ntrains = len(tt.cores[0]) if ncores > 0 else 0

    # Swap bond indices
    for n in range(ntrains):
        for k in range(ncores):
            tt.cores[k][n] = np.transpose(tt.cores[k][n], (3, 1, 2, 0))

    # Revert the train direction
    tt.cores = tt.cores[::-1]

    return tt
