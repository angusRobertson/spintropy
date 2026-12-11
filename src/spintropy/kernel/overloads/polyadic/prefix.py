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
    from spintropy import Opium, Polyadic
    from spintropy.kernel.overloads.polyadic.size import size as psize

    # Check consistency
    if not isinstance(p, Polyadic):
        raise ValueError('p must be a Polyadic.')

    p = copy.deepcopy(p)

    # Represent scalar prefix as a dimensioned scaled identity
    # DIV: a36c70bafd7e83a55c0437
    if not isinstance(a, Polyadic) and _is_scalar(a):
        a = Opium(psize(p)[0], _dense_scalar(a))

    # Check the dimensions
    if len(a.shape) != 2 or a.shape[1] != psize(p)[0]:
        raise ValueError('matrix dimension mismatch.')

    # Update prefix array, with a polyadic prefix as a copy of its own
    # KEEP: 9ea45f3b1a5967b452e0a5
    p.prefix = [copy.deepcopy(a) if isinstance(a, Polyadic) else a] + p.prefix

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
