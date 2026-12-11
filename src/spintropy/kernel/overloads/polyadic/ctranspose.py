"""
Computes the Hermitian conjugate of a matrix in a polyadic
representation. Syntax:

    p = ctranspose(p)

Translated from @polyadic/ctranspose.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/ctranspose.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps
import copy

if TYPE_CHECKING:
    from spintropy import Polyadic


def ctranspose(p: Polyadic) -> Polyadic:
    """Compute the conjugate transpose of a polyadic.

    Parameters
    ----------
    p : Polyadic
        A Polyadic object.

    Returns
    -------
    Polyadic
        The Hermitian conjugate polyadic.
    """
    p = copy.deepcopy(p)

    # Conjugate-transpose every core
    for n in range(len(p.cores)):
        for k in range(len(p.cores[n])):
            if callable(p.cores[n][k]):
                action = p.cores[n][k]
                p.cores[n][k] = p.core_adj[n][k]
                p.core_adj[n][k] = action
                p.core_dims[n][k] = p.core_dims[n][k][::-1]
            else:
                p.cores[n][k] = _ctranspose(p.cores[n][k])

    # Process prefix and suffix: swap and conjugate-transpose
    new_prefix = list(reversed(p.suffix))
    for n in range(len(new_prefix)):
        new_prefix[n] = _ctranspose(new_prefix[n])
    new_suffix = list(reversed(p.prefix))
    for n in range(len(new_suffix)):
        new_suffix[n] = _ctranspose(new_suffix[n])
    p.prefix = new_prefix
    p.suffix = new_suffix

    return p


def _ctranspose(obj: np.ndarray | sps.spmatrix | Polyadic | complex) -> np.ndarray | sps.spmatrix | Polyadic | complex:
    """Conjugate-transpose a single matrix or Polyadic."""
    from spintropy import Polyadic

    if isinstance(obj, Polyadic):
        return ctranspose(obj)
    if sps.issparse(obj):
        return obj.conj().T
    if isinstance(obj, np.ndarray):
        return obj.conj().T
    # Scalar
    return np.conj(obj)
