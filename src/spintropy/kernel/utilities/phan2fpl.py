"""
Projects a spatial intensity distribution into the Fokker-Planck
space, using it as the image painted by the spin state supplied.
Syntax:

    rho = phan2fpl(phan, rho)

Parameters:

    phan  - phantom (the spatial distribution of the amplitude
            of the specified spin state)

    rho   - Liouville space state vector

Outputs:

    rho   - Fokker-Planck state vector

Translated from phan2fpl.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=phan2fpl.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def phan2fpl(phan: np.ndarray, rho: np.ndarray | sps.spmatrix) -> np.ndarray:
    """Projects a spatial distribution into Fokker-Planck space.

    Parameters
    ----------
    phan : numpy.ndarray
        Phantom array (1D, 2D, or 3D real array).
    rho : numpy.ndarray or sparse matrix
        Liouville space state vector (column vector).

    Returns
    -------
    numpy.ndarray
        Fokker-Planck state vector.
    """

    # Check consistency
    _grumble(phan, rho)

    # Convert rho to dense column if sparse
    if sps.issparse(rho):
        rho = rho.toarray()
    rho = np.asarray(rho).flatten()

    # Stretch the phantom and kron it with the spin state
    rho = np.kron(phan.flatten(order='F'), rho)

    # Return as column vector
    rho = rho.reshape(-1, 1)

    return rho


def _grumble(phan: np.ndarray, rho: np.ndarray | sps.spmatrix) -> None:
    """Consistency enforcement for phan2fpl inputs."""

    if sps.issparse(rho):
        rho_arr = rho.toarray()
    else:
        rho_arr = np.asarray(rho)
    if rho_arr.ndim == 2 and rho_arr.shape[1] != 1:
        raise ValueError('rho must be a column vector.')
    if rho_arr.ndim > 2:
        raise ValueError('rho must be a column vector.')

    if not isinstance(phan, np.ndarray):
        raise ValueError('the phantom must be a 1D, 2D or 3D array of real numbers.')
    if phan.ndim not in (1, 2, 3):
        raise ValueError('the phantom must be a 1D, 2D or 3D array of real numbers.')
    if not np.isrealobj(phan):
        raise ValueError('the phantom must be a 1D, 2D or 3D array of real numbers.')


# Q: "How many members of a certain demographic group does
#     it take to perform a specified task?"
#
# A: "A finite number: one to perform the task and the rem-
#     ainder to act in a manner stereotypical of the group
#     in question."
