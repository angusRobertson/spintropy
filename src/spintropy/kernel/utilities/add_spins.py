"""
Reduction of direct products of two su(2) irreps.

Syntax:

    mult, proj = add_spins(spin_a, spin_b)

Parameters:

    spin_a  - quantum number of the first spin,
              an integer or a half-integer

    spin_b  - quantum number of the second spin,
              an integer or a half-integer

Outputs:

    mult    - multiplicities corresponding to
              the values of the total spin that
              are present

    proj    - projectors that reduce the direct
              product representation, a list of
              matrices

Translated from add_spins.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=add_spins.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import eig, pauli


def add_spins(
    spin_a: int | float | np.integer | np.floating, spin_b: int | float | np.integer | np.floating
) -> tuple[list[int], list[np.ndarray]]:
    """Reduction of direct products of two su(2) irreps.

    Parameters
    ----------
    spin_a : float
        Quantum number of the first spin (integer or half-integer,
        >= 1/2).

    spin_b : float
        Quantum number of the second spin (integer or half-integer,
        >= 1/2).

    Returns
    -------
    mult : list of int
        Multiplicities corresponding to the values of the total spin
        that are present.

    proj : list of ndarray
        Projectors that reduce the direct product representation.
    """

    # Check consistency
    _grumble(spin_a, spin_b)

    # Get the individual irreps
    spin_a_ops = pauli(int(2 * spin_a + 1))
    spin_b_ops = pauli(int(2 * spin_b + 1))

    # Build direct product rep generators
    Sx = sps.kron(spin_a_ops['u'], spin_b_ops['x'], format='csc') + sps.kron(
        spin_a_ops['x'], spin_b_ops['u'], format='csc'
    )
    Sy = sps.kron(spin_a_ops['u'], spin_b_ops['y'], format='csc') + sps.kron(
        spin_a_ops['y'], spin_b_ops['u'], format='csc'
    )
    Sz = sps.kron(spin_a_ops['u'], spin_b_ops['z'], format='csc') + sps.kron(
        spin_a_ops['z'], spin_b_ops['u'], format='csc'
    )

    # Diagonalise Casimir operator
    # DIV: a1239249b06353c0be71c1
    casimir = Sx @ Sx + Sy @ Sy + Sz @ Sz
    D, V = np.linalg.eigh(casimir.toarray())

    # Index Casimir operator eigenvalues, rounded to unsigned 32-bit integers
    D_rounded = np.round(D).astype(np.uint32)
    S_sq, idx_b = np.unique(D_rounded, return_inverse=True)

    # Make projectors
    n_groups = len(S_sq)
    proj = [None] * n_groups
    for n in range(n_groups):
        proj[n] = V[:, idx_b == n]

    # Canonicalise projectors
    mult = [0] * n_groups
    for n in range(n_groups):
        # Set the expectations
        mult[n] = proj[n].shape[1]
        Q = pauli(mult[n])

        # Set Sz eigenvalue order
        Sz_irr = proj[n].conj().T @ Sz.toarray() @ proj[n]
        D_irr, V_irr = eig(Sz_irr)
        idx = np.argsort(D_irr.real)[::-1]

        # Require diagonal Sz
        V_irr = V_irr[:, idx]
        proj[n] = proj[n] @ V_irr
        Sz_check = proj[n].conj().T @ Sz.toarray() @ proj[n]
        if np.linalg.norm(Sz_check - Q['z'].toarray(), ord=1) > np.sqrt(np.finfo(float).eps):
            raise ValueError('irrep canonicalisation failed.')

        # Require real and positive Sx
        Sx_dense = Sx.toarray()
        Qx_dense = Q['x'].toarray()
        Qy_dense = Q['y'].toarray()
        while np.any(proj[n].conj().T @ Sx_dense @ proj[n] + np.sqrt(np.finfo(float).eps) < 0):
            Sx_irr = proj[n].conj().T @ Sx_dense @ proj[n]
            found = False
            for k in range(Sx_irr.shape[1]):
                if np.any(Sx_irr[:, k] + np.sqrt(np.finfo(float).eps) < 0):
                    proj[n][:, k] = -proj[n][:, k]
                    found = True
                    break
            if not found:
                break

        # Verify Sx and Sy match canonical form
        Sx_check = proj[n].conj().T @ Sx_dense @ proj[n]
        Sy_check = proj[n].conj().T @ Sy.toarray() @ proj[n]
        if np.linalg.norm(Sx_check - Qx_dense, ord=1) > np.sqrt(np.finfo(float).eps) or np.linalg.norm(
            Sy_check - Qy_dense, ord=1
        ) > np.sqrt(np.finfo(float).eps):
            raise ValueError('irrep canonicalisation failed.')

    return mult, proj


def _grumble(spin_a: int | float | np.integer | np.floating, spin_b: int | float | np.integer | np.floating) -> None:
    """Consistency enforcement for add_spins."""
    if (
        not isinstance(spin_a, (int, float, np.integer, np.floating))
        or not np.isreal(spin_a)
        or not np.isscalar(spin_a)
        or (2 * spin_a + 1) % 1 != 0
        or spin_a < 0.5
    ):
        raise ValueError('spin_a must be a positive integer or half-integer.')
    if (
        not isinstance(spin_b, (int, float, np.integer, np.floating))
        or not np.isreal(spin_b)
        or not np.isscalar(spin_b)
        or (2 * spin_b + 1) % 1 != 0
        or spin_b < 0.5
    ):
        raise ValueError('spin_b must be a positive integer or half-integer.')
