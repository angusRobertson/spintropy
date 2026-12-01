"""
Performs tensor train multiplication followed by a shrink. Syntax:

    c = mtimes(a, b)

Parameters:

    a - a scalar or a tensor train

    b - a scalar, a tensor train, or a full matrix

Outputs:

    c - a tensor train object, or a full matrix when b
        is a full matrix

Translated from @ttclass/mtimes.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/mtimes.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy

if TYPE_CHECKING:
    from spintropy import TtClass


def mtimes(
    a: TtClass | float | complex,
    b: TtClass | float | complex | np.ndarray,
) -> TtClass | np.ndarray:
    """Multiply tensor train objects or a tensor train by a scalar/matrix.

    Parameters
    ----------
    a : TtClass or scalar
        First operand.
    b : TtClass, scalar, or np.ndarray
        Second operand.

    Returns
    -------
    TtClass or np.ndarray
        The product.
    """
    from spintropy import TtClass
    from spintropy.kernel.overloads.ttclass.ranks import ranks
    from spintropy.kernel.overloads.ttclass.sizes import sizes
    from spintropy.kernel.overloads.ttclass.unit_like import unit_like
    from spintropy.kernel.overloads.ttclass.shrink import shrink
    from spintropy.kernel.overloads.ttclass.norm import norm as ttnorm

    # Decide the type combination
    if isinstance(a, TtClass) and np.isscalar(b):
        # Multiply tensor train by a scalar from the right
        c = copy.deepcopy(a)
        c.coeff = b * c.coeff
        c.tolerance = abs(b) * c.tolerance
        return c

    elif isinstance(a, TtClass) and isinstance(b, np.ndarray) and b.size > 1:
        # Read sizes and ranks of the operands
        a_ncores = len(a.cores)
        a_ntrains = len(a.cores[0]) if a_ncores > 0 else 0
        a_ranks = ranks(a)
        a_sizes = sizes(a)
        b_sizes = list(b.shape)
        if b.ndim == 1:
            b_sizes = [b_sizes[0], 1]
            b = b.reshape(-1, 1)

        # Check consistency
        if int(np.prod(a_sizes[:, 1])) != b_sizes[0]:
            raise ValueError('tensor train and vector sizes should be consistent for multiplication.')

        # Preallocate result
        mc = int(np.prod(a_sizes[:, 0]))
        nc = b_sizes[1]
        c = np.zeros((mc, nc))

        # Loop over the buffers of the operands
        for na in range(a_ntrains):
            # Set current vector as the right-hand side
            d = b.copy()

            # Loop over the cores and perform multiplication
            for ka in range(a_ncores - 1, -1, -1):
                # Reshape the current vector
                left_dim = a_ranks[ka + 1, na] * a_sizes[ka, 1]
                right_dim = int(np.prod(a_sizes[:ka, 1])) * int(np.prod(a_sizes[ka + 1 : a_ncores, 0])) * nc
                d = d.reshape(left_dim, right_dim, order='F')

                # Extract the core and reshape it appropriately
                a_core = a.cores[ka][na].reshape(
                    a_ranks[ka, na], a_sizes[ka, 0], a_sizes[ka, 1], a_ranks[ka + 1, na], order='F'
                )
                a_core = np.transpose(a_core, (0, 1, 3, 2))
                a_core = a_core.reshape(
                    a_ranks[ka, na] * a_sizes[ka, 0], a_ranks[ka + 1, na] * a_sizes[ka, 1], order='F'
                )

                # Perform the contraction
                d = a_core @ d
                d = d.reshape(
                    a_ranks[ka, na],
                    a_sizes[ka, 0],
                    int(np.prod(a_sizes[:ka, 1])) * int(np.prod(a_sizes[ka + 1 : a_ncores, 0])),
                    nc,
                    order='F',
                )
                d = np.transpose(d, (0, 2, 1, 3))

            # Accumulate the result
            c = c + a.coeff[na] * d.reshape(mc, nc, order='F')

        # An imaginary part that is all zero is not kept
        if np.iscomplexobj(c) and not np.any(c.imag):
            c = c.real

        return c

    elif np.isscalar(a) and isinstance(b, TtClass):
        # Multiply tensor train by a scalar from the left
        c = copy.deepcopy(b)
        c.coeff = a * c.coeff
        c.tolerance = abs(a) * c.tolerance
        return c

    elif isinstance(a, TtClass) and isinstance(b, TtClass):
        # Read sizes and ranks of the operands
        a_ncores = len(a.cores)
        a_ntrains = len(a.cores[0]) if a_ncores > 0 else 0
        a_ranks = ranks(a)
        a_sizes = sizes(a)
        b_ncores = len(b.cores)
        b_ntrains = len(b.cores[0]) if b_ncores > 0 else 0
        b_ranks = ranks(b)
        b_sizes = sizes(b)

        # Check consistency
        if a_ncores != b_ncores or not np.array_equal(a_sizes[:, 1], b_sizes[:, 0]):
            raise ValueError('tensor train structures must be consistent.')

        # Preallocate the result
        # new_cores[nc][na * b_ntrains + nb] for flattened indexing
        new_cores = [[None] * (a_ntrains * b_ntrains) for _ in range(a_ncores)]
        new_coeff = np.zeros(a_ntrains * b_ntrains, dtype=complex)
        new_tolerance = np.zeros(a_ntrains * b_ntrains, dtype=float)

        # Loop over the buffers of the operands
        idx = 0
        for nb in range(b_ntrains):
            for na in range(a_ntrains):
                # Loop over the cores
                for nc in range(a_ncores):
                    # Extract cores from the operands
                    core_of_a = a.cores[nc][na].copy()
                    core_of_b = b.cores[nc][nb].copy()

                    # Run the index contraction:
                    # [la, ma, na, ra] * [lb, mb, nb, rb] -> [la*lb, ma, nb, ra*rb]
                    core_of_a = np.transpose(core_of_a, (0, 3, 1, 2)).reshape(
                        a_ranks[nc, na] * a_ranks[nc + 1, na] * a_sizes[nc, 0], a_sizes[nc, 1], order='F'
                    )
                    core_of_b = np.transpose(core_of_b, (1, 2, 0, 3)).reshape(
                        b_sizes[nc, 0],
                        b_sizes[nc, 1] * b_ranks[nc, nb] * b_ranks[nc + 1, nb],
                        order='F',
                    )
                    core_of_c = (core_of_a @ core_of_b).reshape(
                        a_ranks[nc, na],
                        a_ranks[nc + 1, na],
                        a_sizes[nc, 0],
                        b_sizes[nc, 1],
                        b_ranks[nc, nb],
                        b_ranks[nc + 1, nb],
                        order='F',
                    )
                    core_of_c = np.transpose(core_of_c, (0, 4, 2, 3, 1, 5))

                    # Store the core of the result
                    new_cores[nc][idx] = core_of_c.reshape(
                        a_ranks[nc, na] * b_ranks[nc, nb],
                        a_sizes[nc, 0],
                        b_sizes[nc, 1],
                        a_ranks[nc + 1, na] * b_ranks[nc + 1, nb],
                        order='F',
                    )

                # Multiply coefficients
                new_coeff[idx] = a.coeff[na] * b.coeff[nb]

                if a.coeff[na] == 0 or b.coeff[nb] == 0:
                    # The summand is exactly zero
                    new_tolerance[idx] = 0.0
                else:
                    # Compute the norm of the current summand
                    tt_current = TtClass()
                    tt_current.coeff = np.array([a.coeff[na] * b.coeff[nb]])
                    tt_current.cores = [[new_cores[nc_][idx]] for nc_ in range(a_ncores)]
                    tt_current.tolerance = np.array([0.0])
                    norm_current = ttnorm(tt_current, 'fro')

                    # Update accuracy
                    new_tolerance[idx] = norm_current * (
                        a.tolerance[na] / abs(a.coeff[na]) + b.tolerance[nb] / abs(b.coeff[nb])
                    )

                idx += 1

        # An imaginary part that is all zero is not kept
        if not np.any(new_coeff.imag):
            new_coeff = new_coeff.real

        # Write the output data structure
        c = TtClass()
        c.coeff = new_coeff
        c.cores = new_cores
        c.tolerance = new_tolerance

        # Filter out zero coefficients
        pos = np.nonzero(c.coeff)[0]
        if len(pos) > 0:
            c.coeff = c.coeff[pos]
            for k in range(len(c.cores)):
                c.cores[k] = [c.cores[k][i] for i in pos]
            c.tolerance = c.tolerance[pos]
        else:
            c = 0 * unit_like(c)

        # Compress the answer
        c = shrink(c)

        return c

    else:
        # Complain and bomb out
        raise ValueError('both operands must be either scalars or tensor trains.')
