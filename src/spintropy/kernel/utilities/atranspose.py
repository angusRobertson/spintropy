"""
Anti-diagonal array transpose. Syntax:

    M = atranspose(M)

Parameters:

    M - a transposable array

Outputs:

    M - a transposable array

Translated from atranspose.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=atranspose.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def atranspose(M: np.ndarray | sps.spmatrix) -> np.ndarray | sps.spmatrix:
    """Anti-diagonal array transpose.

    Rotates the matrix by 180 degrees and then transposes.

    Parameters
    ----------
    M : np.ndarray or sps.spmatrix
        A numeric 2D array.

    Returns
    -------
    M : np.ndarray or sps.spmatrix
        The anti-diagonal transpose of the input.
    """

    # Check consistency
    _grumble(M)

    # Rotate and transpose
    if sps.issparse(M):
        # For sparse matrices: flip both axes then transpose
        M = M[::-1, ::-1].T
    else:
        M = np.rot90(M, 2).T

    return M


def _grumble(M: np.ndarray | sps.spmatrix) -> None:
    """Consistency enforcement for atranspose inputs."""

    if not isinstance(M, (np.ndarray, sps.spmatrix)):
        raise ValueError('M must be a numeric array.')


# Overheard at the reception following David Deutch's lecture on
# Constructor Theory at the Oxford Physics Department in 2012:
#
# A - "It is not very often that you see so clearly
#      what is wrong with modern physics."
#
# B - "And what would that be?"
#
# A - "The existence of this man. The possibility
#      of his existence."
