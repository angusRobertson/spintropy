"""
Computes a Hermitian conjugate of a matrix in a tensor train
representation. Syntax:

    ttrain = ctranspose(ttrain)

Parameters:

    ttrain - tensor train representation of a matrix

Outputs:

    ttrain - Hermitian conjugate of the input tensor train

Translated from @ttclass/ctranspose.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/ctranspose.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy

if TYPE_CHECKING:
    from spintropy import TtClass


def ctranspose(ttrain: TtClass) -> TtClass:
    """Compute the Hermitian conjugate of a tensor train.

    Swaps the middle two dimensions of all cores and then
    conjugates the entire tensor train.

    Parameters
    ----------
    ttrain : TtClass
        A tensor train object.

    Returns
    -------
    TtClass
        The conjugate-transposed tensor train.
    """
    from spintropy.kernel.overloads.ttclass.conj import conj

    ttrain = copy.deepcopy(ttrain)

    # Read tensor sizes and ranks
    ncores = len(ttrain.cores)
    ntrains = len(ttrain.cores[0]) if ncores > 0 else 0

    # Swap the middle dimensions of all cores
    for n in range(ntrains):
        for k in range(ncores):
            ttrain.cores[k][n] = np.transpose(ttrain.cores[k][n], (0, 2, 1, 3))

    # Conjugate the result
    ttrain = conj(ttrain)

    return ttrain
