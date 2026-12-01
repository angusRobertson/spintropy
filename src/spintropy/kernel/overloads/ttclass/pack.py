"""
This subroutine packs all trains from the addition buffer
into a single tensor train, but does not perform the recom-
pression. Normally you should not call it directly, use
ttclass/shrink instead. Syntax:

    ttout = pack(tt)

Parameters:

    tt  -  tensor train object with unprocessed additions

Outputs:

    ttout - tensor train with additions buffer absorbed
            into the cores of the tensor, but not re-
            compressed

Translated from @ttclass/pack.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/pack.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy

if TYPE_CHECKING:
    from spintropy import TtClass


def pack(tt: TtClass) -> TtClass:
    """Pack all buffered trains into a single tensor train.

    Combines all trains in the addition buffer into a single
    tensor train with block-diagonal bond structure. Does not
    perform recompression.

    Parameters
    ----------
    tt : TtClass
        A tensor train object with unprocessed additions.

    Returns
    -------
    TtClass
        A tensor train with a single train in the buffer.
    """
    from spintropy import TtClass
    from spintropy.kernel.overloads.ttclass.sizes import sizes
    from spintropy.kernel.overloads.ttclass.ranks import ranks

    # Read tensor ranks and dimensions
    sz = sizes(tt)
    rnk = ranks(tt)
    d = len(tt.cores)
    N = len(tt.cores[0]) if d > 0 else 0

    # Fast return if possible
    if N == 1:
        return copy.deepcopy(tt)

    # Total rank of all summands
    R = np.sum(rnk, axis=1)
    R[0] = 1
    R[d] = 1

    # Preallocate a single tensor train for all summands
    # DIV: e6394d8a73d39896147b65
    core = [[None] for _ in range(d)]
    for k in range(d):
        core[k][0] = np.zeros(
            (R[k], sz[k, 0], sz[k, 1], R[k + 1]),
            dtype=complex,
        )

    # Collect buffered trains in a single tensor train
    # rr[k, n] = cumulative sum of ranks at core k, for trains 0..n
    rr = np.zeros((d + 1, N + 1), dtype=int)
    rr[:, 1:] = np.cumsum(rnk, axis=1)

    for n in range(N):
        if d > 1:
            # First core: top-left bond index is 0 (single entry point),
            # right bond index gets the coefficient
            core[0][0][
                0,
                :,
                :,
                rr[1, n] : rr[1, n + 1],
            ] = tt.coeff[n] * tt.cores[0][n]
            # Interior cores: block-diagonal placement
            for k in range(1, d - 1):
                core[k][0][
                    rr[k, n] : rr[k, n + 1],
                    :,
                    :,
                    rr[k + 1, n] : rr[k + 1, n + 1],
                ] = tt.cores[k][n]
            # Last core: right bond index is 0 (single exit point)
            core[d - 1][0][
                rr[d - 1, n] : rr[d - 1, n + 1],
                :,
                :,
                0,
            ] = tt.cores[d - 1][n][:, :, :, 0]
        else:
            # Special case of one-site tensor trains
            core[0][0][0, :, :, 0] = core[0][0][0, :, :, 0] + tt.coeff[n] * tt.cores[0][n][0, :, :, 0]

    # A core whose imaginary part is all zero is real
    for k in range(d):
        if not np.any(core[k][0].imag):
            core[k][0] = core[k][0].real

    # Construct empty ttclass array and fill the fields
    ttout = TtClass()
    ttout.coeff = np.array([1.0])
    ttout.cores = core
    ttout.tolerance = np.array([abs(np.sum(tt.tolerance))])

    return ttout
