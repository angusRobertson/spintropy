"""
Computes the transpose of a matrix in a polyadic representa-
tion. Syntax:

    p = transpose(p)

Translated from @polyadic/transpose.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/transpose.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps
import copy

if TYPE_CHECKING:
    from spintropy import Polyadic


def transpose(p: Polyadic) -> Polyadic:
    """Compute the transpose of a polyadic (no conjugation).

    Parameters
    ----------
    p : Polyadic
        A Polyadic object.

    Returns
    -------
    Polyadic
        The transposed polyadic.
    """
    p = copy.deepcopy(p)

    # Transpose every core
    for n in range(len(p.cores)):
        for k in range(len(p.cores[n])):
            p.cores[n][k] = _transpose(p.cores[n][k])

    # Process prefix and suffix: swap and transpose
    new_prefix = list(reversed(p.suffix))
    for n in range(len(new_prefix)):
        new_prefix[n] = _transpose(new_prefix[n])
    new_suffix = list(reversed(p.prefix))
    for n in range(len(new_suffix)):
        new_suffix[n] = _transpose(new_suffix[n])
    p.prefix = new_prefix
    p.suffix = new_suffix

    return p


def _transpose(obj: np.ndarray | sps.spmatrix | Polyadic | complex) -> np.ndarray | sps.spmatrix | Polyadic | complex:
    """Transpose a single matrix or Polyadic."""
    from spintropy import Polyadic

    if isinstance(obj, Polyadic):
        return transpose(obj)
    if sps.issparse(obj):
        return obj.T
    if isinstance(obj, np.ndarray):
        return obj.T
    # Scalar
    return obj
