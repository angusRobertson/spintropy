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
    from spintropy import Opium, Polyadic
    from spintropy.kernel.overloads.polyadic.size import size as psize

    # Check consistency
    if not isinstance(p, Polyadic):
        raise ValueError('p must be a Polyadic.')

    p = copy.deepcopy(p)

    # Represent scalar suffix as a dimensioned scaled identity
    # DIV: 5a3c4435563ec46fe8f9fb
    if not isinstance(a, Polyadic) and _is_scalar(a):
        a = Opium(psize(p)[1], _dense_scalar(a))

    # Check the dimensions
    if len(a.shape) != 2 or psize(p)[1] != a.shape[0]:
        raise ValueError('matrix dimension mismatch.')

    # Update suffix array, with a polyadic suffix as a copy of its own
    # KEEP: 57bb775470568a89098244
    p.suffix = p.suffix + [copy.deepcopy(a) if isinstance(a, Polyadic) else a]

    return p


def _is_scalar(a: object) -> bool:
    """Return True for a number, or a one-element array or sparse matrix."""

    if np.isscalar(a):
        return True
    if not isinstance(a, np.ndarray) and not sps.issparse(a):
        return False
    return bool(np.prod(a.shape) == 1)


def _dense_scalar(x: object) -> object:
    """A one-element array, a sparse one included, as a plain dense array, and a number as it is: the opium takes the
    number a one-element array holds in the array's own data type, and refuses a logical one."""

    if sps.issparse(x):
        return x.toarray()
    if isinstance(x, np.ndarray):
        return np.asarray(x)
    return x
