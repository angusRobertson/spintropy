"""
A dummy function that mirrors the inflate() command for
polyadics, but is not supposed to do anything to proper
numerical arrays. Syntax:

    A = inflate(A)

Translated from @double/inflate.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=double/inflate.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def inflate(a: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """No-op inflate for numerical arrays.

    This function exists to provide a uniform ``inflate()``
    interface. When called on a polyadic object, ``inflate``
    expands it into a full matrix. When called on a numeric
    array (this function), it simply returns the input
    unchanged.

    Parameters
    ----------
    a : np.ndarray or sps.spmatrix or scalar
        A numerical object.

    Returns
    -------
    np.ndarray or sps.spmatrix or scalar
        The same object, unchanged.
    """

    # No effect on numeric arrays
    return a
