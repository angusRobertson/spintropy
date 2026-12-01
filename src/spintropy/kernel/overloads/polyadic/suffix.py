"""
Adds suffix matrices to a polyadic. Anything the polyadic
multiplies will first be multiplied by the suffix matri-
ces. Syntax:

    p = suffix(p, a)

Parameters:

    p   -   Polyadic object

    a   -   suffix matrix

Outputs:

    p   -   Polyadic object

Note: a suffix can be a Polyadic itself.

Translated from @polyadic/suffix.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/suffix.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps
import copy

if TYPE_CHECKING:
    from spintropy import Polyadic


def suffix(p: Polyadic, a: Polyadic | np.ndarray | sps.spmatrix | complex) -> Polyadic:
    """Add a suffix matrix to a polyadic.

    Parameters
    ----------
    p : Polyadic
        The Polyadic object to modify.
    a : numeric or Polyadic
        The suffix matrix.

    Returns
    -------
    Polyadic
        The modified Polyadic with suffix applied.
    """
    from spintropy import Polyadic
    from spintropy.kernel.overloads.polyadic.size import size as psize

    # Check consistency
    if not isinstance(p, Polyadic):
        raise ValueError('p must be a Polyadic.')

    p = copy.deepcopy(p)

    # Absorb the suffix
    # DIV: 5a3c4435563ec46fe8f9fb
    if _takes_scalar_branch(p, a):
        # Multiply the last core of each term
        scalar = _scalar_value(a)
        for n in range(len(p.cores)):
            p.cores[n][-1] = scalar * p.cores[n][-1]

    else:
        # Check the dimensions
        a_shape = a.shape if hasattr(a, 'shape') else psize(a)
        p_dims = psize(p)
        if (a_shape[0] if hasattr(a_shape, '__len__') else a_shape) != p_dims[1]:
            raise ValueError('matrix dimension mismatch.')

        # Update suffix array
        p.suffix = p.suffix + [a]

    return p


def _takes_scalar_branch(p: Polyadic, a: object) -> bool:
    """Return True for a number, or a one-element numeric array that the dimension check would refuse."""
    from spintropy.kernel.overloads.polyadic.size import size as psize

    if np.isscalar(a):
        return True
    if not isinstance(a, np.ndarray) and not sps.issparse(a):
        return False
    if np.prod(a.shape) != 1:
        return False
    return a.ndim == 0 or psize(p)[1] != 1


def _scalar_value(x: object) -> object:
    """Return the number that a one-element numeric array holds."""

    if sps.issparse(x):
        return x.toarray().reshape(-1)[0].item()
    if isinstance(x, np.ndarray):
        return x.reshape(-1)[0].item()
    return x
