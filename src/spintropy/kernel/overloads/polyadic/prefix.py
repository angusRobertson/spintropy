"""
Adds prefix matrices to a polyadic. Anything the polyadic
multiplies will subsequently be multiplied by the prefix
matrices. Syntax:

    p = prefix(a, p)

Parameters:

    a   -   prefix matrix

    p   -   Polyadic object

Outputs:

    p   -   Polyadic object

Note: a prefix can be a Polyadic itself.

Translated from @polyadic/prefix.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/prefix.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps
import copy

if TYPE_CHECKING:
    from spintropy import Polyadic


def prefix(a: Polyadic | np.ndarray | sps.spmatrix | complex, p: Polyadic) -> Polyadic:
    """Add a prefix matrix to a polyadic.

    Parameters
    ----------
    a : numeric or Polyadic
        The prefix matrix.
    p : Polyadic
        The Polyadic object to modify.

    Returns
    -------
    Polyadic
        The modified Polyadic with prefix applied.
    """
    from spintropy import Polyadic
    from spintropy.kernel.overloads.polyadic.size import size as psize

    # Check consistency
    if not isinstance(p, Polyadic):
        raise ValueError('p must be a Polyadic.')

    p = copy.deepcopy(p)

    # Absorb the prefix
    # DIV: a36c70bafd7e83a55c0437
    if _takes_scalar_branch(a, p):
        # Multiply the first core of each term
        scalar = _scalar_value(a)
        for n in range(len(p.cores)):
            p.cores[n][0] = scalar * p.cores[n][0]

    else:
        # Check the dimensions
        a_shape = a.shape if hasattr(a, 'shape') else psize(a)
        p_dims = psize(p)
        if (a_shape[1] if hasattr(a_shape, '__len__') and len(a_shape) > 1 else a_shape) != p_dims[0]:
            raise ValueError('matrix dimension mismatch.')

        # Update prefix array
        p.prefix = [a] + p.prefix

    return p


def _takes_scalar_branch(a: object, p: Polyadic) -> bool:
    """Return True for a number, or a one-element numeric array that the dimension check would refuse."""
    from spintropy.kernel.overloads.polyadic.size import size as psize

    if np.isscalar(a):
        return True
    if not isinstance(a, np.ndarray) and not sps.issparse(a):
        return False
    if np.prod(a.shape) != 1:
        return False
    return a.ndim < 2 or psize(p)[0] != 1


def _scalar_value(x: object) -> object:
    """Return the number that a one-element numeric array holds."""

    if sps.issparse(x):
        return x.toarray().reshape(-1)[0].item()
    if isinstance(x, np.ndarray):
        return x.reshape(-1)[0].item()
    return x
