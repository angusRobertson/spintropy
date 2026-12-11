"""
Returns True if none of the elements of the polyadic are Inf
or NaN. Syntax:

    answ = allfinite(p)

Parameters:

    p    - a Polyadic object

Outputs:

    answ - boolean True if all numeric data
           in the polyadic object is finite

Translated from @polyadic/allfinite.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=polyadic/allfinite.m

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps

if TYPE_CHECKING:
    from spintropy import Opium, Polyadic


def allfinite(p: Polyadic) -> bool:
    """Check whether all numeric data in the polyadic is finite.

    Parameters
    ----------
    p : Polyadic
        A Polyadic object.

    Returns
    -------
    bool
        True if all elements are finite, False otherwise.
    """
    # Check the core array
    for n in range(len(p.cores)):
        for k in range(len(p.cores[n])):
            if not callable(p.cores[n][k]) and not _is_allfinite(p.cores[n][k]):
                return False

    # Check prefix and suffix arrays
    for n in range(len(p.prefix)):
        if not _is_allfinite(p.prefix[n]):
            return False
    for n in range(len(p.suffix)):
        if not _is_allfinite(p.suffix[n]):
            return False

    # All finite
    return True


def _is_allfinite(obj: np.ndarray | sps.spmatrix | Polyadic | Opium | complex) -> bool:
    """Check if a single object has all finite elements."""
    from spintropy import Opium, Polyadic

    if isinstance(obj, Polyadic):
        return allfinite(obj)
    if isinstance(obj, Opium):
        return obj.allfinite()
    if sps.issparse(obj):
        return np.all(np.isfinite(obj.data)) if obj.nnz > 0 else True
    if isinstance(obj, np.ndarray):
        return bool(np.all(np.isfinite(obj)))
    # Scalar
    return bool(np.isfinite(obj))
