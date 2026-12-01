"""
Mean of elements of a tensor train representation of a
matrix. Syntax:

    answer = mean(ttrain, dim)

Parameters:

    ttrain - a tensor train representation of a matrix

    dim    - dimension to operate on (dim=0 for rows,
             dim=1 for columns); when omitted, the first
             non-singleton dimension is used

Outputs:

    answer - the mean value computed along the specified
             dimension

Translated from @ttclass/mean.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/mean.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def mean(ttrain: TtClass, dim: int | None = None) -> TtClass | np.ndarray:
    """Compute the mean along a dimension of a tensor train.

    Parameters
    ----------
    ttrain : TtClass
        A tensor train object.
    dim : int, optional
        Dimension along which to compute the mean. 0 for rows
        (first mode), 1 for columns (second mode). If None,
        the first non-singleton dimension is chosen.

    Returns
    -------
    TtClass or np.ndarray
        The tensor train with the mean computed, or a scalar
        array if all modes become singleton.
    """
    from spintropy import TtClass
    from spintropy.kernel.overloads.ttclass.ranks import ranks
    from spintropy.kernel.overloads.ttclass.sizes import sizes
    from spintropy.kernel.overloads.ttclass.full import full

    # Get sizes and ranks
    ncores = len(ttrain.cores)
    ntrains = len(ttrain.cores[0]) if ncores > 0 else 0
    tt_ranks = ranks(ttrain)
    tt_sizes = sizes(ttrain)

    # If all dimensions are singleton, return a scalar immediately
    if np.all(tt_sizes == 1):
        return full(ttrain)

    # If dim is omitted, choose first non-singleton dimension
    if dim is None:
        dim = 0

        # Check the columns first, so that the rows win when both are non-singleton
        for k in [1, 0]:
            if not np.all(tt_sizes[:, k] == 1):
                dim = k

    # Make an auxiliary tensor train
    answer = TtClass()
    answer.coeff = ttrain.coeff.copy()
    answer.tolerance = np.zeros(ntrains, dtype=float)
    answer.cores = [[None] * ntrains for _ in range(ncores)]

    # Run through all tensor trains
    for n in range(ntrains):
        # Run through all cores
        for k in range(ncores):
            # Sum the appropriate dimension in each core
            # dim=0 -> sum over axis 1 (rows), dim=1 -> sum over axis 2 (cols)
            core_sum = np.sum(ttrain.cores[k][n], axis=dim + 1)

            # Reshape the core and divide by the corresponding dimension
            if dim == 0:
                answer.cores[k][n] = (
                    core_sum.reshape(tt_ranks[k, n], 1, tt_sizes[k, 1], tt_ranks[k + 1, n]) / tt_sizes[k, 0]
                )
            elif dim == 1:
                answer.cores[k][n] = (
                    core_sum.reshape(tt_ranks[k, n], tt_sizes[k, 0], 1, tt_ranks[k + 1, n]) / tt_sizes[k, 1]
                )
            else:
                raise ValueError('incorrect dimension specification.')

    # If all modes are singleton, transform to a scalar
    answer_sizes = sizes(answer)
    if np.all(answer_sizes == 1):
        answer = full(answer)

    return answer
