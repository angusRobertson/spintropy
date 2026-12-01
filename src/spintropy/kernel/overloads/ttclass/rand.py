"""
Generates a tensor train representation of a matrix with random
tensor train cores, same physical index topology as the tensor
train supplied, and user-specified bond ranks. Syntax:

    tt = rand(tt, ttrank)

Parameters:

    tt     - a tensor train object

    ttrank - bond rank, a positive integer

Outputs:

    tt     - a tensor train object

Translated from @ttclass/rand.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/rand.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import copy

if TYPE_CHECKING:
    from spintropy import TtClass


def rand(tt: TtClass, ttrank: int | float | np.integer | np.floating) -> TtClass:
    """Generate a random tensor train with specified bond rank.

    Creates a tensor train with the same mode sizes as the input
    but with random core entries and the specified bond dimension.

    Parameters
    ----------
    tt : TtClass
        A tensor train object (used only for topology).
    ttrank : int or integer-valued float
        The bond rank (a positive integer).

    Returns
    -------
    TtClass
        A tensor train with random cores.
    """
    from spintropy.kernel.overloads.ttclass.sizes import sizes

    # Check consistency
    _grumble(tt, ttrank)

    # Take the bond rank as a Python integer, which numpy's rand requires
    ttrank = int(ttrank)

    tt = copy.deepcopy(tt)

    # Read tensor train sizes
    d = len(tt.cores)
    sz = sizes(tt)

    # Reallocate cores as single-train
    tt.cores = [[None] for _ in range(d)]

    # Fill the cores with random elements
    if d == 1:
        tt.cores[0][0] = np.random.rand(1, sz[0, 0], sz[0, 1], 1)
    else:
        tt.cores[0][0] = np.random.rand(1, sz[0, 0], sz[0, 1], ttrank)
        for k in range(1, d - 1):
            tt.cores[k][0] = np.random.rand(ttrank, sz[k, 0], sz[k, 1], ttrank)
        tt.cores[d - 1][0] = np.random.rand(ttrank, sz[d - 1, 0], sz[d - 1, 1], 1)

    # Unit coefficient and zero tolerance
    tt.coeff = np.array([1.0 + 0j])
    tt.tolerance = np.array([0.0])

    return tt


def _grumble(tt: TtClass, ttrank: int | float | np.integer | np.floating) -> None:
    """Consistency enforcement."""
    from spintropy import TtClass

    if not isinstance(tt, TtClass):
        raise ValueError('tt must be a tensor train object.')
    if not np.isscalar(ttrank) or not np.isreal(ttrank) or ttrank < 1 or ttrank != int(ttrank):
        raise ValueError('ttrank must be a positive real integer.')
