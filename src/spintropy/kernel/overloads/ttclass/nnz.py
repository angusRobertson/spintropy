"""
Counts non-zero elements in all cores of a tensor train. Syntax:

    answer = nnz(ttrain)

Parameters:

    ttrain - tensor train object

Outputs:

    answer - number of non-zero elements in all tensor train cores

Translated from @ttclass/nnz.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/nnz.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def nnz(ttrain: TtClass) -> int:
    """Count non-zero elements in all cores.

    Parameters
    ----------
    ttrain : TtClass
        A tensor train object.

    Returns
    -------
    int
        Total number of non-zero elements in all cores.
    """
    answer = 0
    for k in range(len(ttrain.cores)):
        for n in range(len(ttrain.cores[k])):
            answer += int(np.count_nonzero(ttrain.cores[k][n]))
    return answer
