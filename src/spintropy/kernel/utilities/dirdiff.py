"""
Directional derivatives of the matrix exponential. Implements Equation 11
of Najfeld and Havel (https://doi.org/10.1006/aama.1995.1017) and Equation
16 of Goodwin and Kuprov (https://doi.org/10.1063/1.4928978). Syntax:

    D = dirdiff(spin_system, A, B, T, N)

Parameters:

    A - Hamiltonian at the reference point, corresponding
        to exp(-1i*A*T) propagator

    B - differentiation direction (if a matrix) or directions
        (if a list of matrices)

    T - the time to use in exp(-1i*A*T)

    N - block dimension of the auxiliary matrix, use N=2
        to get the propagator and its first derivative

Outputs:

    D - a list of matrices [D0, D1, D2, ...] of Eq 18
        in Goodwin and Kuprov

Translated from dirdiff.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    david.goodwin@inano.au.dk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=dirdiff.m

"""

from __future__ import annotations

import copy
import math
import numpy as np
import scipy.sparse as sps

from spintropy import add_citation, propagator


@add_citation('Najfeld1995', 'Matrix exponential derivatives')
@add_citation('Goodwin2015', 'Auxiliary matrix formalism')
def dirdiff(
    spin_system: dict,
    A: np.ndarray | sps.spmatrix,
    B: np.ndarray | sps.spmatrix | list[np.ndarray | sps.spmatrix],
    T: int | float | np.integer | np.floating,
    N: int | float | np.integer | np.floating,
) -> list[np.ndarray | sps.spmatrix]:
    """Directional derivatives of the matrix exponential via
    auxiliary matrix method.

    Parameters
    ----------
    spin_system : dict
        Spinach spin system data structure.
    A : ndarray or sparse matrix
        Hamiltonian at the reference point.
    B : ndarray, sparse matrix, or list thereof
        Differentiation direction(s).
    T : float
        Time for exp(-1i*A*T).
    N : int or integer-valued float
        Block dimension of the auxiliary matrix (>= 2).

    Returns
    -------
    D : list
        List of N matrices [D0, D1, D2, ...].
    """

    # Check consistency
    _grumble(A, B, T, N)

    # Take the block dimension as a Python integer, which range requires
    N = int(N)

    # Get matrix dimension
    dim = A.shape[0]

    # Preallocate auxiliary matrix blocks
    auxmat = [[None for _ in range(N)] for _ in range(N)]

    # Fill with zero matrices
    for ni in range(N):
        for ki in range(N):
            auxmat[ni][ki] = sps.csc_matrix((dim, dim))

    # Fill off-diagonal blocks with B matrices
    if isinstance(B, list):
        for ni in range(N - 1):
            auxmat[ni][ni + 1] = B[ni]
    else:
        for ni in range(N - 1):
            auxmat[ni][ni + 1] = B

    # Fill diagonal blocks with A
    for ni in range(N):
        auxmat[ni][ni] = A

    # Assemble into a single block matrix
    auxmat_full = sps.bmat(auxmat, format='csc')

    # Tighten up exponentiation tolerance
    spin_system_local = copy.deepcopy(spin_system)
    spin_system_local['tols']['prop_chop'] = 1e-14

    # Exponentiate auxiliary matrix
    auxmat_full = propagator(spin_system_local, auxmat_full, T)

    # Extract directional derivatives
    D = [None] * N
    for ni in range(N):
        row_start = 0
        row_end = dim
        col_start = dim * ni
        col_end = dim * (ni + 1)

        if sps.issparse(auxmat_full):
            block = auxmat_full[row_start:row_end, col_start:col_end]
        else:
            block = auxmat_full[row_start:row_end, col_start:col_end]

        # Multiply the block by the factorial of its index
        D[ni] = math.factorial(ni) * block

    return D


def _grumble(
    A: np.ndarray | sps.spmatrix,
    B: np.ndarray | sps.spmatrix | list[np.ndarray | sps.spmatrix],
    T: int | float | np.integer | np.floating,
    N: int | float | np.integer | np.floating,
) -> None:
    """Consistency enforcement for dirdiff inputs."""
    if (
        not isinstance(N, (int, float, np.integer, np.floating))
        or not np.isreal(N)
        or not np.isscalar(N)
        or N < 2
        or N != int(N)
    ):
        raise ValueError('N must be a real integer greater than 1.')
    N = int(N)
    if isinstance(B, list):
        if len(B) != N - 1:
            raise ValueError('number of B matrices must equal N-1.')
        for bi in B:
            if A.shape[0] != A.shape[1]:
                raise ValueError('A and B must be square matrices.')
            if bi.shape[0] != bi.shape[1]:
                raise ValueError('A and B must be square matrices.')
    else:
        if A.shape[0] != A.shape[1]:
            raise ValueError('A and B must be square matrices.')
        if B.shape[0] != B.shape[1]:
            raise ValueError('A and B must be square matrices.')
    if not isinstance(T, (int, float, np.integer, np.floating)) or not np.isreal(T) or not np.isscalar(T):
        raise ValueError('T must be a real scalar.')
