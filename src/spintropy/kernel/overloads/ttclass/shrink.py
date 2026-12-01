"""
Approximates a given tensor train with lower TT-ranks. Syntax:

    ttrain = shrink(ttrain)

Parameters:

    ttrain - a tensor train object

Outputs:

    ttrain - compressed tensor train object with
             left-to-right orthogonalisation; when
             every mode size is one, the result is
             returned as a dense scalar array

Translated from @ttclass/shrink.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/shrink.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def shrink(ttrain: TtClass) -> TtClass | np.ndarray:
    """Pack, orthogonalize, and truncate a tensor train.

    Packs all buffered trains into one, orthogonalizes
    left-to-right, checks the norm, truncates, and returns
    a single compressed tensor train. If the result is a
    scalar, returns it as a dense array.

    Parameters
    ----------
    ttrain : TtClass
        A tensor train object.

    Returns
    -------
    TtClass or np.ndarray
        The compressed tensor train, or a scalar if all
        mode sizes are 1.
    """
    from spintropy.kernel.overloads.ttclass.pack import pack
    from spintropy.kernel.overloads.ttclass.ttort import ttort
    from spintropy.kernel.overloads.ttclass.truncate import truncate
    from spintropy.kernel.overloads.ttclass.unit_like import unit_like
    from spintropy.kernel.overloads.ttclass.full import full
    from spintropy.kernel.overloads.ttclass.sizes import sizes

    # Read train sizes
    d = len(ttrain.cores)

    # Summation
    ttrain = pack(ttrain)

    # Left-to-right orthogonalisation
    # KEEP: 2eb6469e1768afa62aa7b9
    ttrain, _ = ttort(ttrain, +1)

    # Check the norm and escape if the object is zero
    nrm = ttrain.coeff[0] * np.linalg.norm(ttrain.cores[d - 1][0].ravel(), 2)
    if nrm == 0:
        return 0 * unit_like(ttrain)

    # Truncation
    ttrain = truncate(ttrain)

    # Convert to a scalar if appropriate
    sz = sizes(ttrain)
    if np.all(sz[:, 0] == 1) and np.all(sz[:, 1] == 1):
        ttrain = full(ttrain)

    return ttrain
