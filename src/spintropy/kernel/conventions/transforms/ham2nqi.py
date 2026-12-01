"""
Converts a single-spin Hamiltonian back into the Zeeman
and quadrupolar interaction parameters that had been used to
generate it.

Syntax:

    omega, Q = ham2nqi(H)

Parameters:

    H     - single-spin Hamiltonian written in the Zeeman basis
            for a spin of any multiplicity

Outputs:

    omega - Larmor frequencies, rad/s (3-element array)

    Q     - symmetric traceless quadrupolar coupling tensor,
            rad/s (3x3 matrix)

The outputs are returned such that:

    H = omega[0]*Sx + omega[1]*Sy + omega[2]*Sz +
             + [Sx Sy Sz] @ Q @ [Sx Sy Sz].T

An error is produced if the Hamiltonian contains any terms
(for example, cubic) beyond those, or if it is not Hermitian
and traceless.

Translated from ham2nqi.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=ham2nqi.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import irr_sph_ten, pauli, sphten2mat


def ham2nqi(H: np.ndarray | sps.spmatrix) -> tuple[np.ndarray, np.ndarray]:
    """Converts a single-spin Hamiltonian back into the Zeeman and
    quadrupolar interaction parameters."""

    # Check consistency
    _grumble(H)

    # Convert to dense if sparse
    if sps.issparse(H):
        H = H.toarray()

    # Get multiplicity and basis operators
    mult = H.shape[0]
    T = irr_sph_ten(mult)
    S = pauli(mult)

    # Convert spin operators to dense for trace calculations
    Sx = S['x'].toarray() if sps.issparse(S['x']) else S['x']
    Sy = S['y'].toarray() if sps.issparse(S['y']) else S['y']
    Sz = S['z'].toarray() if sps.issparse(S['z']) else S['z']

    # Get Larmor frequencies (rad/s)
    omega = np.zeros(3)
    omega[0] = np.real(np.trace(Sx.conj().T @ H) / np.linalg.norm(Sx, 'fro') ** 2)
    omega[1] = np.real(np.trace(Sy.conj().T @ H) / np.linalg.norm(Sy, 'fro') ** 2)
    omega[2] = np.real(np.trace(Sz.conj().T @ H) / np.linalg.norm(Sz, 'fro') ** 2)

    # Spin > 1/2
    if mult > 2:
        # Get quadratic expansion coefficients, the rank-2 tensors being T[4] to T[8]
        rank2 = np.zeros(5, dtype=complex)
        for i in range(5):
            Ti = T[4 + i].toarray() if sps.issparse(T[4 + i]) else np.asarray(T[4 + i])
            rank2[i] = np.trace(Ti.conj().T @ H) / np.linalg.norm(Ti, 'fro') ** 2

        # Translate quadratic part (rad/s)
        Q = sphten2mat(None, None, rank2)
        Q = np.real(Q)

    else:
        # Spin 1/2
        Q = np.zeros((3, 3))

    # Run an explicit reconstruction
    HR = (
        omega[0] * Sx
        + omega[1] * Sy
        + omega[2] * Sz
        + Q[0, 0] * Sx @ Sx
        + Q[1, 0] * Sy @ Sx
        + Q[2, 0] * Sz @ Sx
        + Q[0, 1] * Sx @ Sy
        + Q[1, 1] * Sy @ Sy
        + Q[2, 1] * Sz @ Sy
        + Q[0, 2] * Sx @ Sz
        + Q[1, 2] * Sy @ Sz
        + Q[2, 2] * Sz @ Sz
    )

    # Double-check reconstruction
    if np.linalg.norm(H - HR, 2) > 1e-6 * np.linalg.norm(H, 2):
        raise ValueError('this Hamiltonian has terms of cubic or higher order.')

    return omega, Q


def _grumble(H: np.ndarray | sps.spmatrix) -> None:
    """Input validation for ham2nqi."""

    # Convert to dense for checks if sparse
    if sps.issparse(H):
        H_dense = H.toarray()
    else:
        H_dense = np.asarray(H)

    # Must be numeric
    if not np.issubdtype(H_dense.dtype, np.number):
        raise ValueError('H must be traceless, Hermitian, and at least 2x2.')

    # Must be at least 2x2
    if H_dense.size < 4:
        raise ValueError('H must be traceless, Hermitian, and at least 2x2.')

    # Must be Hermitian
    # DIV: 739ae8c9356130aae33028
    if not np.allclose(H_dense, H_dense.conj().T, atol=1e-12):
        raise ValueError('H must be traceless, Hermitian, and at least 2x2.')

    # Must be traceless
    # DIV: ffc8265c1a5195b6bb2745
    if abs(np.trace(H_dense)) > 10 * np.finfo(float).eps * np.linalg.norm(H_dense, 2):
        raise ValueError('H must be traceless, Hermitian, and at least 2x2.')

    # The reconstruction is Hermitian, so its loose check must not admit an anti-Hermitian part
    # DIV: f67c529f14663316840fea
    if np.linalg.norm(H_dense - H_dense.conj().T, 2) / 2 > 10 * np.finfo(float).eps * np.linalg.norm(H_dense, 2):
        raise ValueError('H must be traceless, Hermitian, and at least 2x2.')
