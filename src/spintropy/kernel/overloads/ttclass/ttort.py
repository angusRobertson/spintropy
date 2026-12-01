"""
Performs TT-orthogonalisation for a tensor train (or for each tensor
train in a buffered sum). Syntax:

    tt, lognrm = ttort(tt, direct, compute_lognrm)

Parameters:

    direct=+1 - {default} gives left-to-right orthogonality,
    direct=-1 - gives right-to-left orthogonality

    tt     - tensor train object, possibly with buffered sums

    compute_lognrm - True to normalise all buffered trains and
                     return the natural logs of their norms in
                     lognrm, with tt.coeff reset to ones; False
                     by default

Outputs:

    tt     - tensor train object with all terms in the buffe-
             red sum has all of them orthogonalised in the
             direction requested

    lognrm - when compute_lognrm is True, all buffered trains
             are also normalised and the natural logs of their
             norms are returned in the vector lognrm; None
             otherwise. Use this option if the tensor norm is
             likely to exceed np.finfo(float).max=1.7977e+308.

Note: normally you should not call this subroutine directly.

Translated from @ttclass/ttort.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/ttort.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy

if TYPE_CHECKING:
    from spintropy import TtClass


# KEEP: 1cdb268617d6e857188439
# DIV: dd6b8e5c5b286d27e1ba3d
def ttort(
    tt: TtClass,
    direct: int = +1,
    compute_lognrm: bool = False,
) -> tuple[TtClass, np.ndarray | None]:
    """Perform TT-orthogonalisation of a tensor train.

    Parameters
    ----------
    tt : TtClass
        A tensor train object.
    direct : int, optional
        +1 for left-to-right (default), -1 for right-to-left.
    compute_lognrm : bool, optional
        Take the natural logs of the train norms out into lognrm and
        reset tt.coeff to ones. Default False, because this flag is
        not additive: it moves the accumulated norms out of the
        returned train, so flipping it changes tt itself.

    Returns
    -------
    tt : TtClass
        The orthogonalised tensor train.
    lognrm : numpy.ndarray or None
        Natural logs of the norms of each train, None when
        compute_lognrm is False.
    """
    from spintropy.kernel.overloads.ttclass.sizes import sizes
    from spintropy.kernel.overloads.ttclass.ranks import ranks

    # DIV: f50bf17b338756de2b25c5
    tt = copy.deepcopy(tt)

    # Read tensor ranks and dimensions
    sz = sizes(tt)
    rnk = ranks(tt)
    d = tt.ncores
    N = tt.ntrains

    # Compute logs of norms
    # DIV: 9aead5d9a022c9da0a9068
    lognrm = None
    if compute_lognrm:
        lognrm = np.log(tt.coeff.astype(complex))
        tt.coeff = np.ones(N, dtype=complex)

    # Decide the direction
    if direct == +1:
        # Left-to-right direction
        # Loop over buffered trains
        for n in range(N):
            # Get the ranks of the current train
            r = rnk[:, n].copy()

            # TT-orthogonalise left-to-right
            for k in range(d - 1):
                # Shape cores into matrices
                B = tt.cores[k][n].reshape(r[k] * sz[k, 0] * sz[k, 1], r[k + 1], order='F')
                C = tt.cores[k + 1][n].reshape(r[k + 1], sz[k + 1, 0] * sz[k + 1, 1] * r[k + 2], order='F')

                # Run orthogonal-triangular decomposition
                Q, R_mat = np.linalg.qr(B, mode='reduced')
                nrm = np.linalg.norm(R_mat, 2)

                # Take care of the norm
                if nrm > 0:
                    R_mat = R_mat / nrm
                    if compute_lognrm:
                        lognrm[n] = lognrm[n] + np.log(nrm)
                    else:
                        tt.coeff[n] = tt.coeff[n] * nrm

                # Multiply triangular part forward
                C = R_mat @ C
                rnew = Q.shape[1]

                # Fold the cores back
                tt.cores[k][n] = Q.reshape(r[k], sz[k, 0], sz[k, 1], rnew, order='F')
                tt.cores[k + 1][n] = C.reshape(rnew, sz[k + 1, 0], sz[k + 1, 1], r[k + 2], order='F')

                # Update the ranks
                r[k + 1] = rnew

            # Take care of the last norm
            nrm = np.linalg.norm(tt.cores[d - 1][n].ravel(), 2)
            if nrm > 0:
                tt.cores[d - 1][n] = tt.cores[d - 1][n] / nrm
                if compute_lognrm:
                    lognrm[n] = lognrm[n] + np.log(nrm)
                else:
                    tt.coeff[n] = tt.coeff[n] * nrm

    elif direct == -1:
        # Right-to-left direction
        # Loop over buffered trains
        for n in range(N):
            # Get the ranks of the current train
            r = rnk[:, n].copy()

            # TT-orthogonalise right-to-left
            for k in range(d - 1, 0, -1):
                # Shape cores into matrices
                B = tt.cores[k][n].reshape(r[k], sz[k, 0] * sz[k, 1] * r[k + 1], order='F')
                C = tt.cores[k - 1][n].reshape(r[k - 1] * sz[k - 1, 0] * sz[k - 1, 1], r[k], order='F')

                # Run orthogonal-triangular decomposition
                Q, R_mat = np.linalg.qr(B.T, mode='reduced')
                nrm = np.linalg.norm(R_mat, 2)

                # Take care of the norm
                if nrm > 0:
                    R_mat = R_mat / nrm
                    if compute_lognrm:
                        lognrm[n] = lognrm[n] + np.log(nrm)
                    else:
                        tt.coeff[n] = tt.coeff[n] * nrm

                # Multiply triangular part backward
                C = C @ R_mat.T
                rnew = Q.shape[1]

                # Fold the cores back
                tt.cores[k][n] = Q.T.reshape(rnew, sz[k, 0], sz[k, 1], r[k + 1], order='F')
                tt.cores[k - 1][n] = C.reshape(r[k - 1], sz[k - 1, 0], sz[k - 1, 1], rnew, order='F')

                # Update the ranks
                r[k] = rnew

            # Take care of the last norm
            nrm = np.linalg.norm(tt.cores[0][n].ravel(), 2)
            if nrm > 0:
                tt.cores[0][n] = tt.cores[0][n] / nrm
                if compute_lognrm:
                    lognrm[n] = lognrm[n] + np.log(nrm)
                else:
                    tt.coeff[n] = tt.coeff[n] * nrm

    else:
        # Complain and bomb out
        raise ValueError('unrecognized direction.')

    return tt, lognrm
