"""
A floating-point precision consistent check for whether
a particular matrix is traceless. Syntax:

    A = istraceless(M)

Parameters:

    M - a matrix of any dimension

Outputs:

    A - True if the matrix is traceless to ap-
        propriate precision, False otherwise

Translated from istraceless.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=istraceless.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import isnumeric
from spintropy import cheap_norm


def istraceless(M: np.ndarray | sps.spmatrix | list | tuple | int | float | complex) -> bool:
    """Checks if a matrix is traceless within floating-point precision.

    Parameters
    ----------
    M : np.ndarray, sparse matrix, or array-like
        A square matrix. A list, tuple or Python number is converted to
        an array (a bare number becomes 1x1).

    Returns
    -------
    bool
        True if the matrix is traceless to appropriate precision.
    """

    # Check consistency
    _grumble(M)

    # Convert the array-likes a caller writes into float arrays, a bare number becoming 1x1
    if not (isinstance(M, np.ndarray) or sps.issparse(M)):
        M = np.asarray(M)
        if M.dtype.kind in 'iu':
            M = M.astype(float)
        if M.ndim == 0:
            M = M.reshape(1, 1)

    # Working precision
    if sps.issparse(M):
        precision = np.finfo(M.dtype).eps
    elif isinstance(M, np.ndarray):
        precision = np.finfo(M.dtype).eps
    else:
        precision = np.finfo(float).eps

    # Cheapest norm of M
    norm_m = cheap_norm(M)

    # Compute the trace
    if sps.issparse(M):
        tr = M.diagonal().sum()
    else:
        tr = np.trace(M)

    # Decide if M is traceless
    result = abs(tr) <= precision * norm_m

    return result


def _grumble(M: object) -> None:
    """Consistency enforcement for istraceless inputs."""

    # A string, a boolean or any other non-numeric value is not numeric
    if not isnumeric(M):
        raise ValueError('M must be numeric.')
