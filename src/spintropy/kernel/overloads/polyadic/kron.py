"""
Kronecker product function for polyadics. Syntax:

    c = kron(a, b)

Parameters:

    a, b - Polyadic or numeric objects

Outputs:

    c - Polyadic object

This operation bundles the inputs into a nested polyadic object.

Translated from @polyadic/kron.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/kron.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps
import copy

if TYPE_CHECKING:
    from spintropy import Opium, Polyadic


def kron(a: Polyadic | Opium | np.ndarray | sps.spmatrix, b: Polyadic | Opium | np.ndarray | sps.spmatrix) -> Polyadic:
    """Kronecker product for polyadics.

    Parameters
    ----------
    a : Polyadic or Opium or np.ndarray or sps.spmatrix
        Left operand.
    b : Polyadic or Opium or np.ndarray or sps.spmatrix
        Right operand.

    Returns
    -------
    Polyadic
        The Kronecker product as a polyadic.
    """
    from spintropy import Polyadic
    from spintropy.kernel.overloads.polyadic.simplify import simplify

    # Check consistency
    _grumble(a, b)

    # Put the new term inside the polyadic structure
    if isinstance(a, Polyadic) and (not isinstance(b, Polyadic)) and len(a.prefix) == 0 and len(a.suffix) == 0:
        # Append b to core lists of a
        c = copy.deepcopy(a)
        for n in range(len(a.cores)):
            c.cores[n] = c.cores[n] + [b]
            c.core_dims[n] = c.core_dims[n] + [None]
            c.core_adj[n] = c.core_adj[n] + [None]

    elif (not isinstance(a, Polyadic)) and isinstance(b, Polyadic) and len(b.prefix) == 0 and len(b.suffix) == 0:
        # Prepend a to core lists of b
        c = copy.deepcopy(b)
        for n in range(len(b.cores)):
            c.cores[n] = [a] + c.cores[n]
            c.core_dims[n] = [None] + c.core_dims[n]
            c.core_adj[n] = [None] + c.core_adj[n]

    else:
        # Make a nested polyadic
        c = Polyadic([[copy.deepcopy(a), copy.deepcopy(b)]])

    # Simplify
    c = simplify(c)

    return c


def _grumble(a: Polyadic | Opium | np.ndarray | sps.spmatrix, b: Polyadic | Opium | np.ndarray | sps.spmatrix) -> None:
    """Consistency enforcement for kron inputs."""
    from spintropy import Polyadic

    if not isinstance(a, Polyadic) and not _is_numeric(a):
        raise ValueError('operands must be either matrices or polyadics.')
    if not isinstance(b, Polyadic) and not _is_numeric(b):
        raise ValueError('operands must be either matrices or polyadics.')


def _is_numeric(obj: object) -> bool:
    """Check if an object is numeric: a number, an array, a sparse matrix or an Opium."""
    from spintropy import Opium

    # DIV: 4511cad801461c879ae70e
    if isinstance(obj, Opium):
        return True
    if isinstance(obj, (np.ndarray, np.generic)):
        return True
    if sps.issparse(obj):
        return True
    if isinstance(obj, (int, float, complex)):
        return True
    return False
