"""
Interaction representation transformation with respect to a specified
Hamiltonian to specified order in perturbation theory
(https://doi.org/10.1063/1.4928978). Syntax:

    Hr = intrep(spin_system, H0, H, T, order)

Parameters:

    H0     - the Hamiltonian with respect to which the
             interaction representation transformation
             is to be done, typically Zeeman Hamiltonian

    H      - laboratory frame Hamiltonian H0+H1 that is
             to be transformed into the interaction rep-
             resentation, typically the full Hamiltonian

    T      - period of the H0 propagator

    order  - perturbation theory order in the rotating
             frame transformation, this may be np.inf

Outputs:

    Hr     - Hamiltonian in the interaction representation

Note: the auxiliary matrix method is massively faster than
      either commutator series or diagonalisation.

Translated from intrep.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=intrep.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.linalg import logm, expm
from math import comb, factorial

from spintropy import add_citation, propagator, report, clean_up, dirdiff, num2str


@add_citation('Goodwin2015', 'Auxiliary matrix formalism')
def intrep(
    spin_system: dict,
    H0: np.ndarray | sps.spmatrix,
    H: np.ndarray | sps.spmatrix,
    T: int | float | np.integer | np.floating,
    order: int | float | np.integer | np.floating,
) -> np.ndarray | sps.spmatrix:
    """Interaction representation transformation with respect to
    a specified Hamiltonian to specified order."""

    # Check consistency
    _grumble(H0, H, order)

    # Confirm that T is indeed the period
    P = propagator(spin_system, H0, T)
    if sps.issparse(P):
        period_error = sps.linalg.norm(P - sps.eye(P.shape[0], format='csc'), 1)
    else:
        period_error = np.linalg.norm(P - np.eye(P.shape[0]), 1)
    if period_error > 1e-6:
        raise ValueError('the value of T supplied is not a period of exp(-i*H0*t) propagator.')

    # Compute the norms
    norm_h0 = sps.linalg.norm(H0, 1) if sps.issparse(H0) else np.linalg.norm(H0, 1)
    H1 = H - H0
    norm_h1 = sps.linalg.norm(H1, 1) if sps.issparse(H1) else np.linalg.norm(H1, 1)

    # Report the norms
    report(spin_system, 'rotating frame period: ' + num2str(T) + ' seconds')
    report(spin_system, 'H0 (lab frame) 1-norm: ' + num2str(norm_h0))
    report(spin_system, 'H1 (lab frame) 1-norm: ' + num2str(norm_h1))

    # Confirm that norms are sensible
    if norm_h1 > norm_h0:
        raise ValueError('norm of H1 found to be bigger than norm of H0: H1 must be a perturbation.')

    # Decide the theory order
    if order == 0:
        # Shortcut for high field
        Hr = H - H0

    elif np.isinf(order):
        # Shortcut for infinite order
        H_dense = H.toarray() if sps.issparse(H) else np.asarray(H)
        Hr = (1j / T) * logm(expm((-1j * H_dense * T).astype(complex)))

    else:
        # Get the derivatives
        D = dirdiff(spin_system, H0, H - H0, T, int(order) + 1)

        # Get the first term
        Hr = (1j / T) * (D[0].conj().T @ D[1])

        # Get the rest of the series
        for n in range(2, int(order) + 1):
            for k in range(1, n + 1):
                Hr = Hr + (1j / T) * (comb(n - 1, k - 1) * D[n - k].conj().T @ D[k] / factorial(n))

    # Clean up the output
    Hr = clean_up(spin_system, (Hr + Hr.conj().T) / 2, spin_system['tols']['liouv_zero'])

    # Return matrix density statistics
    if sps.issparse(Hr):
        nnz = Hr.nnz
        density = 100 * nnz / (Hr.shape[0] * Hr.shape[1])
        is_sparse = True
    else:
        nnz = np.count_nonzero(Hr)
        density = 100 * nnz / Hr.size
        is_sparse = False

    report(
        spin_system,
        'int. rep. Hamiltonian dimension '
        + num2str(Hr.shape[0])
        + ', nnz '
        + num2str(nnz)
        + ', density '
        + num2str(density)
        + '%, sparsity '
        + num2str(is_sparse),
    )

    return Hr


def _grumble(
    H0: np.ndarray | sps.spmatrix, H: np.ndarray | sps.spmatrix, order: int | float | np.integer | np.floating
) -> None:
    """Consistency enforcement for intrep."""

    # Check that H and H0 are exactly Hermitian square matrices, keeping a sparse operand sparse
    for matrix in (H, H0):
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            hermitian = False
        elif sps.issparse(matrix):
            hermitian = (matrix != matrix.conj().T).nnz == 0
        else:
            hermitian = bool(np.array_equal(matrix, matrix.conj().T))
        if not hermitian:
            raise ValueError('both H and H0 must be Hermitian.')

    if not np.isinf(order):
        # KEEP: a7e92a658d798e716b7c12
        if not np.isrealobj(order) or order < 0 or order % 1 != 0:
            raise ValueError('unsupported rotating frame transformation theory order.')


# There is no difference between communism and socialism, except in the
# means of achieving the same ultimate end: communism proposes to enslave
# men by force, socialism - by vote. It is merely the difference between
# murder and suicide.
#
# Ayn Rand
