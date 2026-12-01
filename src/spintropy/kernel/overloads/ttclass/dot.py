"""
Dot product of TT representations of matrices. Syntax:

    c = dot(a, b)

Parameters:

    a, b  - tensor train objects representing numerical
            arrays of consistent dimensions and having
            the same internal topology

Outputs:

    c     - inner product of a and b

Translated from @ttclass/dot.m

MATLAB implementation author(s):

    d.savostyanov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ttclass/dot.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spintropy import TtClass


def dot(a: TtClass, b: TtClass) -> TtClass:
    """Compute the dot product of two tensor trains.

    Computes ctranspose(a) * b.

    Parameters
    ----------
    a : TtClass
        First tensor train.
    b : TtClass
        Second tensor train.

    Returns
    -------
    scalar or TtClass
        The inner product of a and b.
    """
    from spintropy.kernel.overloads.ttclass.ctranspose import ctranspose
    from spintropy.kernel.overloads.ttclass.mtimes import mtimes

    # Check consistency
    _grumble(a, b)

    # Compute the product
    c = mtimes(ctranspose(a), b)

    return c


def _grumble(a: TtClass, b: TtClass) -> None:
    """Consistency enforcement."""
    from spintropy import TtClass
    from spintropy.kernel.overloads.ttclass.sizes import sizes

    if not isinstance(a, TtClass) or not isinstance(b, TtClass):
        raise ValueError('both inputs should be tensor trains.')
    if len(a.cores) != len(b.cores) or not np.array_equal(sizes(a), sizes(b)):
        raise ValueError('tensor train topologies must be the same.')
