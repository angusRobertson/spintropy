"""
Singlet-singlet RYDMR experiment using the full kinetics superoperator
- computes the singlet yield of a radical pair recombination reaction.
Syntax:

    A = rydmr(spin_system, parameters, H, R, K)

Parameters:

    parameters - dict with fields:
        'tol'  - BiCGSTAB solver tolerance, 1e-2 is generally good

    H - Hamiltonian commutation superoperator in zero external field
    R - relaxation superoperator
    K - chemical kinetics superoperator

Outputs:

    A - fractional singlet yield

Translated from rydmr.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    h.j.hogben@chem.ox.ac.uk
    peter.hore@chem.ox.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=rydmr.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from spintropy import singlet, report, num2str


def rydmr(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> float:
    """Computes singlet-singlet RYDMR yield.

    Parameters
    ----------
    spin_system : dict
        Spin system specification dictionary.
    parameters : dict
        Must contain 'tol' (solver tolerance).
    H : array_like
        Hamiltonian commutation superoperator.
    R : array_like
        Relaxation superoperator.
    K : array_like
        Chemical kinetics superoperator.

    Returns
    -------
    A : float
        Fractional singlet yield.
    """

    # Check consistency
    _grumble(spin_system, parameters, H, R, K)

    # Get the two-electron singlet state
    rp_electrons = spin_system['chem']['rp_electrons']
    S = singlet(spin_system, rp_electrons[0], rp_electrons[1])

    # Compose Liouvillian
    L = H + 1j * R + 1j * K

    # Normalize the singlet
    S_norm = np.linalg.norm(S.toarray().ravel() if sps.issparse(S) else S.ravel(), 2)
    S = S / S_norm

    # Ensure S is a column vector
    if sps.issparse(S):
        S_dense = S.toarray().ravel()
    else:
        S_dense = np.asarray(S).ravel()

    # DIV: 05db775ef4456652edc835
    # Say so if the GPU was asked for and cannot be used
    if 'gpu' in spin_system['sys']['enable']:
        report(spin_system, 'GPU requested, but CuPy provides no bicg - solving on CPU...')

    # Solve L * x = S using BiCG, with atol=0 so that rtol is the only active convergence term
    x, info = spla.bicg(L, S_dense, rtol=parameters['tol'], atol=0.0, maxiter=S_dense.size)

    # Do not let a failed solve pass for a yield
    if info != 0:
        report(spin_system, 'WARNING: bicg did not converge, info=' + num2str(info) + ', yield is unreliable.')

    # Compute singlet yield
    rp_rates = spin_system['chem']['rp_rates']
    A = rp_rates[0] * np.imag(np.conj(S_dense) @ x)

    return float(A)


def _grumble(
    spin_system: dict,
    parameters: dict,
    H: np.ndarray | sps.spmatrix,
    R: np.ndarray | sps.spmatrix,
    K: np.ndarray | sps.spmatrix,
) -> None:
    """Consistency enforcement for rydmr."""
    if (
        not (isinstance(H, np.ndarray) or sps.issparse(H))
        or not (isinstance(R, np.ndarray) or sps.issparse(R))
        or not (isinstance(K, np.ndarray) or sps.issparse(K))
        or not (np.ndim(H) <= 2)
        or not (np.ndim(R) <= 2)
        or not (np.ndim(K) <= 2)
    ):
        raise ValueError('H, R and K arguments must be matrices.')
    if not np.all(np.shape(H) == np.shape(R)) or not np.all(np.shape(R) == np.shape(K)):
        raise ValueError('H, R and K matrices must have the same dimension.')
    if 'tol' not in parameters:
        raise ValueError("solver tolerance should be specified in parameters['tol'] variable.")
    if (
        not np.issubdtype(np.asarray(parameters['tol']).dtype, np.number)
        or not np.isrealobj(parameters['tol'])
        or not (np.size(parameters['tol']) == 1)
        or np.asarray(parameters['tol']) <= 0
    ):
        raise ValueError("parameters['tol'] must be a positive real scalar.")
