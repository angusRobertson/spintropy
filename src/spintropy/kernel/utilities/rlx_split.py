"""
Splits a relaxation superoperator into longitudinal, trans-
verse and mixed components. Syntax:

    R1, R2, Rm = rlx_split(spin_system, R)

Parameters:

    R   - a relaxation superoperator in sphten-liouv
          formalism

Outputs:

    R1  - the part of R acting on purely longitudinal
          single-spin states

    R2  - the part of R acting on purely transverse
          single-spin states

    Rm  - the rest of R

Translated from rlx_split.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rlx_split.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import lin2lm


def rlx_split(spin_system: dict, R: np.ndarray | sps.spmatrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Splits a relaxation superoperator into longitudinal,
    transverse and mixed components.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data object.
    R : numpy.ndarray or scipy.sparse matrix
        A relaxation superoperator in sphten-liouv formalism.

    Returns
    -------
    tuple of (R1, R2, Rm)
        R1 : part acting on purely longitudinal single-spin states
        R2 : part acting on purely transverse single-spin states
        Rm : the rest of R
    """

    # Check consistency
    _grumble(spin_system, R)

    # Interpret the basis
    L, M = lin2lm(spin_system['bas']['basis'])

    # Index single-spin orders
    sso_mask = np.asarray(spin_system['bas']['basis'].astype(bool).sum(axis=1)).ravel() == 1

    # Index longitudinal and transverse states
    long_sso_mask = np.any((L > 0) & (M == 0), axis=1) & sso_mask
    tran_sso_mask = np.any((L > 0) & (M != 0), axis=1) & sso_mask

    # Densify for the block extraction below
    if sps.issparse(R):
        R = R.toarray()

    # Split the relaxation superoperator
    R1 = np.zeros_like(R)
    R1[np.ix_(long_sso_mask, long_sso_mask)] = R[np.ix_(long_sso_mask, long_sso_mask)]

    R2 = np.zeros_like(R)
    R2[np.ix_(tran_sso_mask, tran_sso_mask)] = R[np.ix_(tran_sso_mask, tran_sso_mask)]

    Rm = R - R1 - R2

    return R1, R2, Rm


def _grumble(spin_system: dict, R: np.ndarray | sps.spmatrix) -> None:
    """Consistency enforcement for rlx_split inputs."""

    if 'bas' not in spin_system or 'formalism' not in spin_system.get('bas', {}):
        raise ValueError('spin_system object does not contain the necessary information.')
    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only available in sphten-liouv formalism.')
    if sps.issparse(R):
        if R.shape[0] != R.shape[1]:
            raise ValueError('R must be a square matrix.')
    elif isinstance(R, np.ndarray):
        if R.ndim != 2 or R.shape[0] != R.shape[1]:
            raise ValueError('R must be a square matrix.')
    else:
        raise ValueError('R must be a square matrix.')
