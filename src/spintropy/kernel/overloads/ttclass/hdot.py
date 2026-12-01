"""
Hadamard dot product between two tensor train matrices. Syntax:

    c = hdot(a, b)

Parameters:

    a, b  - tensor train objects representing numerical
            arrays of the same dimensions and having
            the same internal topology

Outputs:

    c     - Hadamard product of a and b, a scalar

Translated from @ttclass/hdot.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/hdot.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def hdot(a: TtClass, b: TtClass) -> complex:
    """Compute the Hadamard dot product of two tensor trains.

    Returns the sum of element-wise products, i.e. trace(a' * b).

    Parameters
    ----------
    a : TtClass
        First tensor train.
    b : TtClass
        Second tensor train.

    Returns
    -------
    complex
        The Hadamard dot product (scalar).
    """
    from spintropy.kernel.overloads.ttclass.ranks import ranks
    from spintropy.kernel.overloads.ttclass.sizes import sizes

    # Check consistency
    _grumble(a, b)

    # Read topology and initialize the answer
    ncores = len(a.cores)
    ntrains_a = len(a.cores[0]) if ncores > 0 else 0
    ranks_a = ranks(a)
    ntrains_b = len(b.cores[0]) if ncores > 0 else 0
    ranks_b = ranks(b)
    mode_sizes = sizes(a)
    c = 0.0

    # Loop over TT buffers
    for na in range(ntrains_a):
        for nb in range(ntrains_b):
            # Multiply coefficients
            x = np.conj(a.coeff[na]) * b.coeff[nb]

            # Loop over TT cores and compute dot product
            for k in range(ncores):
                core_b = b.cores[k][nb].reshape(
                    ranks_b[k, nb], mode_sizes[k, 0] * mode_sizes[k, 1] * ranks_b[k + 1, nb], order='F'
                )
                core_b = x @ core_b if isinstance(x, np.ndarray) else x * core_b
                core_b = core_b.reshape(
                    ranks_a[k, na] * mode_sizes[k, 0] * mode_sizes[k, 1], ranks_b[k + 1, nb], order='F'
                )
                core_a = a.cores[k][na].reshape(
                    ranks_a[k, na] * mode_sizes[k, 0] * mode_sizes[k, 1], ranks_a[k + 1, na], order='F'
                )
                x = core_a.conj().T @ core_b

            # Add to the total
            c = c + x

    # Extract scalar from 1x1 matrix if needed
    if hasattr(c, 'shape') and c.shape == (1, 1):
        c = c[0, 0]

    return c


def _grumble(a: TtClass, b: TtClass) -> None:
    """Consistency enforcement."""
    from spintropy import TtClass
    from spintropy.kernel.overloads.ttclass.sizes import sizes

    if not isinstance(a, TtClass) or not isinstance(b, TtClass):
        raise ValueError('both arguments should be tensor trains.')
    if len(a.cores) != len(b.cores):
        raise ValueError('the number of cores in the arguments must be the same.')
    if not np.array_equal(sizes(a), sizes(b)):
        raise ValueError('tensor train mode sizes are not consistent.')
