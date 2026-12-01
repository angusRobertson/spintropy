"""
Returns mode sizes (physical dimensions of each core) of a tensor
train. Syntax:

    modesizes = sizes(tt)

Parameters:

    tt - tensor train object

Outputs:

    modesizes - ncores by 2 array of physical dimensions
                of tensor train cores

Translated from @ttclass/sizes.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/sizes.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def sizes(tt: TtClass) -> np.ndarray:
    """Return the mode sizes of each core in the tensor train.

    Parameters
    ----------
    tt : TtClass
        A tensor train object.

    Returns
    -------
    np.ndarray
        Array of shape (ncores, 2) with row and column mode sizes.
    """
    ncores = len(tt.cores)
    modesizes = np.zeros((ncores, 2), dtype=int)
    for k in range(ncores):
        modesizes[k, 0] = tt.cores[k][0].shape[1]
        modesizes[k, 1] = tt.cores[k][0].shape[2]
    return modesizes
