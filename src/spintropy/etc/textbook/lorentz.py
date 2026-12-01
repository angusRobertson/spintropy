"""
The (L,0)(+)(0,L) irreducible matrix representation of the
Lorentz group with inversion. Syntax:

    J, K, Kil = lorentz(L)

Parameters:

    L    -   irreducible representation
             rank, e.g. 0.5

Outputs:

    J    -   dict with keys 'x','y','z' for three
             rotation generators

    K    -   dict with keys 'x','y','z' for three
             boost generators

    Kil  -   Killing form (expensive, None unless
             compute_killing is True)

Translated from lorentz.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=lorentz.m

"""

from __future__ import annotations

import numpy as np

from spintropy import pauli


def lorentz(
    L: int | float | np.integer | np.floating, compute_killing: bool = False
) -> tuple[dict, dict, np.ndarray | None]:
    """
    The (L,0)(+)(0,L) irreducible matrix representation of the
    Lorentz group with inversion.

    Parameters
    ----------
    L : float
        Irreducible representation rank (positive integer or
        half-integer, e.g. 0.5, 1, 1.5, ...).

    compute_killing : bool, optional
        If True, compute the Killing form. Default is False.

    Returns
    -------
    J : dict
        Rotation generators with keys 'x', 'y', 'z'.

    K : dict
        Boost generators with keys 'x', 'y', 'z'.

    Kil : np.ndarray or None
        Killing form matrix, or None when compute_killing
        is False.
    """

    # Check consistency
    _grumble(L)

    # Dimension and Pauli blocks
    D = int(2 * L + 1)
    s = pauli(D)

    # Convert Pauli matrices to dense arrays
    sx = s['x'].toarray()
    sy = s['y'].toarray()
    sz = s['z'].toarray()
    Z = np.zeros((D, D), dtype=complex)

    # Rotation generators
    J = {}
    J['x'] = np.block([[sx, Z], [Z, sx]])
    J['y'] = np.block([[sy, Z], [Z, sy]])
    J['z'] = np.block([[sz, Z], [Z, sz]])

    # Boost generators
    K = {}
    K['x'] = np.block([[1j * sx, Z], [Z, -1j * sx]])
    K['y'] = np.block([[1j * sy, Z], [Z, -1j * sy]])
    K['z'] = np.block([[1j * sz, Z], [Z, -1j * sz]])

    # Killing form is expensive, and is declined by default
    Kil: np.ndarray | None = None

    # DIV: c67f338ea9a97d760d4545
    if compute_killing:
        # Collect generators
        gens = [J['x'], J['y'], J['z'], K['x'], K['y'], K['z']]
        n_gens = len(gens)

        # Preallocate Killing form
        Kil = np.zeros((n_gens, n_gens), dtype=complex)

        # Loop over generators
        for n in range(n_gens):
            # Get the first operator adjoint
            AdA = np.kron(np.eye(2 * D, dtype=complex), gens[n]) - np.kron(gens[n].T, np.eye(2 * D, dtype=complex))

            # Loop over generators
            for k in range(n_gens):
                # Get the second operator adjoint
                AdB = np.kron(np.eye(2 * D, dtype=complex), gens[k]) - np.kron(gens[k].T, np.eye(2 * D, dtype=complex))

                # Get the Killing form element
                Kil[n, k] = np.trace(AdA @ AdB)

    return J, K, Kil


def _grumble(L: int | float | np.integer | np.floating) -> None:
    """Consistency enforcement for lorentz inputs."""
    if not isinstance(L, (int, float, np.integer, np.floating)):
        raise ValueError('L must be a positive integer or half-integer.')
    if np.iscomplex(L):
        raise ValueError('L must be a positive integer or half-integer.')
    if not np.isscalar(L):
        raise ValueError('L must be a positive integer or half-integer.')
    if (2 * L) % 1 != 0 or L < 0.5:
        raise ValueError('L must be a positive integer or half-integer.')


# The FBI is the only organization on Earth complaining
# that computer security is too good.
#
# Matt Blaze
