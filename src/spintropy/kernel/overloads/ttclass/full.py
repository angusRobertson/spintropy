"""
Converts a tensor train representation of a matrix into a matrix.

Syntax:

    answer = full(ttrain)

Parameters:

    ttrain - tensor train object

Outputs:

    answer - a full matrix, as a dense NumPy array

Note: the result can be huge, careless use would crash the system.

Translated from @ttclass/full.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/full.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def full(ttrain: TtClass) -> np.ndarray:
    """Convert a tensor train to a dense matrix.

    Contracts all cores of every train in the buffer and sums
    the results weighted by their coefficients.

    Parameters
    ----------
    ttrain : TtClass
        A tensor train object.

    Returns
    -------
    np.ndarray
        The dense matrix represented by the tensor train.

    Warning
    -------
    The result can be huge. Careless use may crash the system.
    """
    from spintropy.kernel.overloads.ttclass.size import size as tsize
    from spintropy.kernel.overloads.ttclass.ranks import ranks
    from spintropy.kernel.overloads.ttclass.sizes import sizes

    # Preallocate the result
    sz = tsize(ttrain)
    answer = np.zeros((sz[0], sz[1]))

    # Get object dimensions
    ncores = len(ttrain.cores)
    ntrains = len(ttrain.cores[0]) if ncores > 0 else 0

    # Get tensor ranks
    ttranks = ranks(ttrain)

    # Get mode sizes
    modesizes = sizes(ttrain)

    # Loop over the buffer
    for n in range(ntrains):
        # Multiply up the tensor train: start from last core
        # Reshape last core from (r_d, m_d, n_d, r_{d+1})
        # to (r_d, m_d * n_d), in column-major order
        next_term = ttrain.cores[ncores - 1][n].reshape(
            ttranks[ncores - 1, n], modesizes[ncores - 1, 0] * modesizes[ncores - 1, 1], order='F'
        )

        for k in range(ncores - 2, -1, -1):
            # Reshape core k from (r_k, m_k, n_k, r_{k+1})
            # to (r_k * m_k * n_k, r_{k+1}) and multiply
            next_term = (
                ttrain.cores[k][n].reshape(
                    ttranks[k, n] * modesizes[k, 0] * modesizes[k, 1], ttranks[k + 1, n], order='F'
                )
                @ next_term
            )

            # Reshape to (r_k, m_k, n_k, prod(m_{k+1:d}), prod(n_{k+1:d}))
            next_term = next_term.reshape(
                ttranks[k, n],
                modesizes[k, 0],
                modesizes[k, 1],
                int(np.prod(modesizes[k + 1 : ncores, 0])),
                int(np.prod(modesizes[k + 1 : ncores, 1])),
                order='F',
            )

            # Permute to (r_k, prod(m_k:d), prod(n_k:d)) and flatten
            next_term = np.transpose(next_term, (0, 3, 1, 4, 2))
            next_term = next_term.reshape(
                ttranks[k, n], int(np.prod(modesizes[k:ncores, 0])) * int(np.prod(modesizes[k:ncores, 1])), order='F'
            )

        # Final reshape to full matrix
        next_term = next_term.reshape(
            int(np.prod(modesizes[0:ncores, 0])), int(np.prod(modesizes[0:ncores, 1])), order='F'
        )

        # Add the matrix to the result
        answer = answer + ttrain.coeff[n] * next_term

    # An imaginary part that is all zero is not kept
    if np.iscomplexobj(answer) and not np.any(answer.imag):
        answer = answer.real

    return answer
