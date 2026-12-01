"""
Stretches arrays into vectors - useful for situations when the
standard reshape is not available. Syntax:

    A = vec(A)

Parameters:

    A - a NumPy array or a TtClass object

Outputs:

    A - a NumPy array or a TtClass object; NumPy input is
        returned as a column vector

WARNING: for tensor trains this operation proceeds by stretching
         every core of the tensor train. The result is not the
         same as column-wise matrix stretching (it is an element
         permutation away from it), but the resulting order of
         elements is consistent with tensor train Kronecker
         product operation output.

Translated from @ttclass/vec.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/vec.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy

if TYPE_CHECKING:
    from spintropy import TtClass


def vec(A: TtClass | np.ndarray) -> TtClass | np.ndarray:
    """Vectorize a tensor train or array.

    For tensor trains, reshapes each core so that the row and
    column mode sizes are merged into a single mode.

    Parameters
    ----------
    A : TtClass or np.ndarray
        The object to vectorize.

    Returns
    -------
    TtClass or np.ndarray
        The vectorized result.

    Warning
    -------
    For tensor trains, element ordering differs from np.ravel
    by a permutation consistent with TT kron.
    """
    from spintropy import TtClass
    from spintropy.kernel.overloads.ttclass.ranks import ranks
    from spintropy.kernel.overloads.ttclass.sizes import sizes

    if isinstance(A, TtClass):
        A = copy.deepcopy(A)

        # Read tensor train sizes and ranks
        ncores = len(A.cores)
        ntrains = len(A.cores[0]) if ncores > 0 else 0
        ttm_ranks = ranks(A)
        ttm_sizes = sizes(A)

        # Reshape the cores
        for n in range(ntrains):
            for k in range(ncores):
                A.cores[k][n] = A.cores[k][n].reshape(
                    ttm_ranks[k, n], ttm_sizes[k, 0] * ttm_sizes[k, 1], 1, ttm_ranks[k + 1, n], order='F'
                )

        return A

    else:
        # Use standard numpy stretch
        return np.asarray(A).ravel(order='F').reshape(-1, 1)
