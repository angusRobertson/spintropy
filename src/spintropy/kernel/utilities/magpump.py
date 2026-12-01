"""
Adds phenomenological pumping terms to the relaxation superoperator
to enable approximate simulation of CIDNP, PHIP and DNP type effects.
Syntax:

    R = magpump(spin_system, R, rho, rate)

Parameters:

    R    - relaxation superoperator, from relaxation()

    rho  - the state to be pumped, from state()

    rate - pumping rate, Hz

Outputs:

    R    - modified relaxation superoperator

Note: for the pumping to work correctly, the unit state population
      (first element) in the state vector that R will be acting on
      must be set to 1.

Note: this function is only available in sphten-liouv formalism, and
      may be called repeatedly if multiple states are pumped.

Translated from magpump.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=magpump.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def magpump(
    spin_system: dict,
    R: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    rate: int | float | np.integer | np.floating,
) -> np.ndarray | sps.spmatrix:
    """Adds phenomenological pumping terms to the relaxation superoperator.

    Parameters
    ----------
    spin_system : dict
        Spinach data object.
    R : ndarray or sparse matrix
        Relaxation superoperator.
    rho : ndarray
        Column state vector to be pumped.
    rate : float
        Pumping rate in Hz.

    Returns
    -------
    ndarray or sparse matrix
        Modified relaxation superoperator with pumping terms added.
    """

    # Check consistency
    _grumble(spin_system, R, rho, rate)

    # Add pumping as a coupling to unit state
    if sps.issparse(rho):
        rho_col = np.asarray(rho.toarray()).flatten()
    else:
        rho_col = np.asarray(rho).flatten()
    if sps.issparse(R):
        # Sparse rank-1 column update: add rate * rho_col to column 0
        nz = np.nonzero(rho_col)[0]
        n_cols = R.shape[1]
        indptr = np.zeros(n_cols + 1, dtype=int)
        indptr[1:] = len(nz)
        update = sps.csc_matrix((rate * rho_col[nz], nz, indptr), shape=R.shape)
        R = R + update
    else:
        # Write into a copy, leaving the caller's matrix alone
        R = R.copy()
        R[:, 0] = R[:, 0] + rate * rho_col

    return R


def _grumble(
    spin_system: dict,
    R: np.ndarray | sps.spmatrix,
    rho: np.ndarray | sps.spmatrix,
    rate: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for magpump inputs."""

    if not (isinstance(R, np.ndarray) or sps.issparse(R)):
        raise ValueError('R must be a matrix.')
    if R.ndim != 2:
        raise ValueError('R must be a matrix.')

    if not isinstance(rho, (np.ndarray,)):
        if sps.issparse(rho):
            rho = rho.toarray()
        else:
            raise ValueError('rho must be a column vector.')
    rho_arr = np.asarray(rho).squeeze()
    if rho_arr.ndim != 1:
        raise ValueError('rho must be a column vector.')

    if not (np.isscalar(rate) and np.isreal(rate)) or not np.isfinite(rate):
        raise ValueError('rate must be a finite real scalar.')

    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available in sphten-liouv formalism.')

    if rho_arr[0] != 0:
        raise ValueError('unit state cannot be pumped.')


# I know of scarcely anything so apt to impress the imagination as the
# wonderful form of cosmic order expressed by the [Central Limit Theorem].
# The law would have been personified by the Greeks and deified, if they
# had known of it. It reigns with serenity and in complete self-effacement,
# amidst the wildest confusion. The huger the mob, and the greater the
# apparent anarchy, the more perfect is its sway. It is the supreme law of
# Unreason. Whenever a large sample of chaotic elements are taken in hand
# and marshalled in the order of their magnitude, an unsuspected and most
# beautiful form of regularity proves to have been latent all along.
#
# Sir Francis Galton
