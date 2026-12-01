"""
Turns the specified states into sinkholes -- any population reaching
them will be summed up and stored forever in a frozen state. This is
useful for state space restriction diagnostics. Syntax:

    L = sinkhole(spin_system, L, states)

Parameters:

    L       - Liouvillian matrix

    states  - a list or array of integers specifying the
              indices (0-based) of the states to be set up
              as sinkholes

Output:

    L       - updated Liouvillian matrix

Note: this functionality is only available in sphten-liouv formalism.

Translated from sinkhole.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sinkhole.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps


def sinkhole(
    spin_system: dict, L: np.ndarray | sps.spmatrix, states: list[int] | np.ndarray
) -> np.ndarray | sps.spmatrix:
    """Zeros out columns of the Liouvillian for specified sinkhole states.

    Parameters
    ----------
    spin_system : dict
        Spinach data object (must use sphten-liouv formalism).
    L : ndarray or sparse matrix
        Square Liouvillian matrix.
    states : array_like of int
        Indices (0-based) of states to turn into sinkholes.

    Returns
    -------
    ndarray or sparse matrix
        Updated Liouvillian matrix with zeroed columns.
    """

    # Check consistency
    _grumble(spin_system, L, states)

    # Convert to array
    states = np.asarray(states, dtype=int)

    # Zero columns corresponding to sinkhole states
    if sps.issparse(L):
        L = L.tolil(copy=True)
        L[:, states] = 0
        L = L.tocsc()
    else:
        # Write into a copy, leaving the caller's matrix alone
        L = L.copy()
        L[:, states] = 0

    return L


def _grumble(spin_system: dict, L: np.ndarray | sps.spmatrix, states: list[int] | np.ndarray) -> None:
    """Input validation for sinkhole."""

    if spin_system['bas']['formalism'] != 'sphten-liouv':
        raise ValueError('this function is only applicable to sphten-liouv formalism.')

    if sps.issparse(L):
        m, n = L.shape
    else:
        L = np.asarray(L)
        if L.ndim != 2:
            raise ValueError('L must be a square matrix.')
        m, n = L.shape
    if m != n:
        raise ValueError('L must be a square matrix.')

    basis_dim = spin_system['bas']['basis'].shape[0]
    if m != basis_dim:
        raise ValueError('dimension of the Liouvillian must match the dimension of the basis set.')

    states = np.asarray(states)
    if not np.isrealobj(states) or not np.issubdtype(states.dtype, np.integer) or np.any(states < 0):
        raise ValueError('states must be a sequence of non-negative integers.')
    if np.any(states >= basis_dim):
        raise ValueError('an element of the states vector exceeds the state space dimension.')
