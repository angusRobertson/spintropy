"""
Kronecker product of two matrices in a tensor train format. Syntax:

    c = kron(a, b)

Parameters:

    a, b - tensor train objects

Outputs:

    c    - a tensor train object

WARNING: the result is not the same as the flat matrix Kronecker pro-
         duct (it is a row and column permutation away from it), but
         the resulting order of elements is consistent with the out-
         put of the tensor train vectorization (ttclass/vec) operati-
         on output.

Translated from @ttclass/kron.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/kron.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def kron(a: TtClass, b: TtClass) -> TtClass:
    """Compute the Kronecker product of two tensor trains.

    Both operands are shrunk first. The result has fused bond
    dimensions and fused mode sizes.

    Parameters
    ----------
    a : TtClass
        First tensor train (must have a single train after shrink).
    b : TtClass
        Second tensor train (must have a single train after shrink).

    Returns
    -------
    TtClass
        The Kronecker product tensor train.

    Warning
    -------
    The element ordering differs from the flat np.kron by a row
    and column permutation.
    """
    from spintropy import TtClass
    from spintropy.kernel.overloads.ttclass.shrink import shrink
    from spintropy.kernel.overloads.ttclass.ranks import ranks
    from spintropy.kernel.overloads.ttclass.sizes import sizes
    from spintropy.kernel.overloads.ttclass.pack import pack
    from spintropy.kernel.overloads.ttclass.ttort import ttort
    from spintropy.kernel.overloads.ttclass.truncate import truncate

    # Shrink a and b, keeping scalar-topology trains as single normalised trains
    a_shrunk = shrink(a)
    b_shrunk = shrink(b)
    a = a_shrunk if isinstance(a_shrunk, TtClass) else truncate(ttort(pack(a), +1)[0])
    b = b_shrunk if isinstance(b_shrunk, TtClass) else truncate(ttort(pack(b), +1)[0])

    # Read sizes and ranks of the operands
    a_ncores = len(a.cores)
    a_ranks = ranks(a)
    a_sizes = sizes(a)
    b_ncores = len(b.cores)
    b_ranks = ranks(b)
    b_sizes = sizes(b)

    # Check consistency
    if a_ncores != b_ncores:
        raise ValueError('tensor train structures must be consistent.')

    # Preallocate the result
    new_cores = [[None] for _ in range(a_ncores)]

    # Kron the cores
    for nc in range(a_ncores):
        core_of_a = a.cores[nc][0].reshape(
            a_ranks[nc, 0] * a_sizes[nc, 0], a_sizes[nc, 1] * a_ranks[nc + 1, 0], order='F'
        )
        core_of_b = b.cores[nc][0].reshape(
            b_ranks[nc, 0] * b_sizes[nc, 0], b_sizes[nc, 1] * b_ranks[nc + 1, 0], order='F'
        )
        core_of_c = np.kron(core_of_b, core_of_a).reshape(
            a_ranks[nc, 0],
            a_sizes[nc, 0],
            b_ranks[nc, 0],
            b_sizes[nc, 0],
            a_sizes[nc, 1],
            a_ranks[nc + 1, 0],
            b_sizes[nc, 1],
            b_ranks[nc + 1, 0],
            order='F',
        )
        new_cores[nc][0] = np.transpose(core_of_c, (0, 2, 3, 1, 6, 4, 5, 7)).reshape(
            a_ranks[nc, 0] * b_ranks[nc, 0],
            b_sizes[nc, 0] * a_sizes[nc, 0],
            b_sizes[nc, 1] * a_sizes[nc, 1],
            a_ranks[nc + 1, 0] * b_ranks[nc + 1, 0],
            order='F',
        )

    # Write the output data structure
    c = TtClass()
    c.coeff = np.array([b.coeff[0] * a.coeff[0]])
    c.cores = new_cores
    if a.coeff[0] == 0 or b.coeff[0] == 0:
        # The result is exactly zero
        c.tolerance = np.array([0.0])
    else:
        # The relative tolerances sum up
        c.tolerance = np.array([abs(a.coeff[0]) * b.tolerance[0] + abs(b.coeff[0]) * a.tolerance[0]])

    return c
