"""
Computes the trace of a tensor train operator. Syntax:

    tttrace = trace(tt)

Parameters:

    tt - tensor train operator

Outputs:

    tttrace - trace of the tensor train operator

Translated from @ttclass/trace.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/trace.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def trace(tt: TtClass) -> complex:
    """Compute the trace of a tensor train matrix.

    Extracts per-core traces and contracts the resulting
    scalar tensor train into a number.

    Parameters
    ----------
    tt : TtClass
        A tensor train object representing a square matrix.

    Returns
    -------
    complex
        The trace of the represented matrix.
    """
    from spintropy import TtClass
    from spintropy.kernel.overloads.ttclass.ranks import ranks
    from spintropy.kernel.overloads.ttclass.sizes import sizes
    from spintropy.kernel.overloads.ttclass.full import full

    # Read sizes and ranks
    ncores = len(tt.cores)
    ntrains = len(tt.cores[0]) if ncores > 0 else 0
    tt_ranks = ranks(tt)
    tt_sizes = sizes(tt)

    # Make an auxiliary tensor train
    ttaux = TtClass()
    ttaux.coeff = tt.coeff.copy()
    ttaux.tolerance = np.zeros(ntrains, dtype=float)
    ttaux.cores = [[None] * ntrains for _ in range(ncores)]

    # Run through all tensor trains
    for n in range(ntrains):
        for k in range(ncores):
            # Only a square core has a trace
            if tt_sizes[k, 0] != tt_sizes[k, 1]:
                raise ValueError('Matrix must be square.')

            # Preallocate a core
            trace_core = np.zeros((tt_ranks[k, n], tt_ranks[k + 1, n]), dtype=complex)

            # Fill in the core
            for j in range(tt_ranks[k + 1, n]):
                for i in range(tt_ranks[k, n]):
                    mat = tt.cores[k][n][i, :, :, j].reshape(tt_sizes[k, 0], tt_sizes[k, 1])
                    trace_core[i, j] = np.trace(mat)

            # Reshape the core
            ttaux.cores[k][n] = trace_core.reshape(tt_ranks[k, n], 1, 1, tt_ranks[k + 1, n])

    # Sum up the auxiliary tensor train
    # DIV: 9de6a71c5f2b04ea38cc1b
    tttrace = full(ttaux)

    return tttrace[0, 0]
