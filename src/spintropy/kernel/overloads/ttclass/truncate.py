"""
Performs right-to-left SVD recompression for a tensor train. This
should not be called directly, use shrink instead. Syntax:

    ttout = truncate(tt)

Parameters:

    tt - a tensor train object with tt.ntrains == 1
         and orthogonalised left-to-right

Outputs:

    ttout - a tensor train object, orthogonalised
            right-to-left

Note: approximation tolerance (in Frobenius norm) is read from
      tt.tolerance property.

Translated from @ttclass/truncate.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/truncate.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy

if TYPE_CHECKING:
    from spintropy import TtClass


def truncate(tt: TtClass) -> TtClass:
    """Perform right-to-left SVD recompression.

    Sweeps from the last core to the first, performing truncated
    SVD at each step to reduce the bond dimensions while staying
    within the tolerance.

    Parameters
    ----------
    tt : TtClass
        A tensor train with a single train, orthogonalised
        left-to-right.

    Returns
    -------
    TtClass
        The recompressed tensor train, orthogonalised
        right-to-left.
    """
    from spintropy.kernel.overloads.ttclass.sizes import sizes
    from spintropy.kernel.overloads.ttclass.ranks import ranks
    from spintropy import frob_chop

    # Check consistency
    _grumble(tt)

    # Read tensor ranks and dimensions
    sz = sizes(tt)
    rnk = ranks(tt)
    d = len(tt.cores)

    # Preallocate the result
    ttout = copy.deepcopy(tt)
    r = rnk[:, 0].copy()

    # Define the relative approximation accuracy
    eps = tt.tolerance[0] / abs(tt.coeff[0])
    eps = eps / np.sqrt(d)

    # SVD cores right-to-left
    for k in range(d - 1, 0, -1):
        C = ttout.cores[k][0].reshape(r[k], sz[k, 0] * sz[k, 1] * r[k + 1], order='F')
        B = ttout.cores[k - 1][0].reshape(r[k - 1] * sz[k - 1, 0] * sz[k - 1, 1], r[k], order='F')

        U, S, Vh = np.linalg.svd(C, full_matrices=False)
        rnew = frob_chop(S, float(eps * np.linalg.norm(S)))
        U = U[:, :rnew]
        S = S[:rnew]
        Vh = Vh[:rnew, :]

        ttout.cores[k][0] = Vh.reshape(rnew, sz[k, 0], sz[k, 1], r[k + 1], order='F')
        ttout.cores[k - 1][0] = (B @ U @ np.diag(S)).reshape(r[k - 1], sz[k - 1, 0], sz[k - 1, 1], rnew, order='F')
        r[k] = rnew

    # Normalise the output
    nrm = np.linalg.norm(ttout.cores[0][0].ravel(), 2)
    ttout.cores[0][0] = ttout.cores[0][0] / nrm
    ttout.coeff[0] = ttout.coeff[0] * nrm

    return ttout


def _grumble(tt: TtClass) -> None:
    """Consistency enforcement."""
    if tt.ntrains > 1:
        raise ValueError('Please sum all tensor trains before calling truncate')
