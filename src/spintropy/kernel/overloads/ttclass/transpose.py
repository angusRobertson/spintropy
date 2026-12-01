"""
Transposes a tensor without complex conjugation. Syntax:

    ttrain = transpose(ttrain)

Parameters:

    ttrain - tensor train representation of a matrix

Outputs:

    ttrain - transpose of the input tensor train

Translated from @ttclass/transpose.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/transpose.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy

if TYPE_CHECKING:
    from spintropy import TtClass


def transpose(ttrain: TtClass) -> TtClass:
    """Transpose a tensor train without complex conjugation.

    Swaps the middle two dimensions (row and column mode sizes)
    of all cores.

    Parameters
    ----------
    ttrain : TtClass
        A tensor train object.

    Returns
    -------
    TtClass
        The transposed tensor train.
    """
    ttrain = copy.deepcopy(ttrain)

    # Read tensor sizes and ranks
    ncores = len(ttrain.cores)
    ntrains = len(ttrain.cores[0]) if ncores > 0 else 0

    # Swap the middle dimensions of all cores
    for n in range(ntrains):
        for k in range(ncores):
            ttrain.cores[k][n] = np.transpose(ttrain.cores[k][n], (0, 2, 1, 3))

    return ttrain
