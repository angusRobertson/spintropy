"""
Arnoldi procedure for the creation of an orthonormal Krylov basis
from repeated action by an operator on a vector. The procedure is
numerically unstable and must be used with caution. Syntax:

    V, H = arnoldi(Op, v0, niter)

Parameters:

    Op     - a callable (function) taking in a column vector
             and returning another column vector

    v0     - starting vector of the Arnoldi process

    niter  - number of iterations to take; the Krylov
             subspace will be niter+1 dimensional

Outputs:

    V - a matrix containing the orthonormal basis vec-
        tors of the Krylov subspace in columns

    H - extended Hessenberg matrix

If exact Krylov breakdown occurs, V and H are truncated to the
completed invariant subspace.

Translated from arnoldi.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=arnoldi.m

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def arnoldi(Op: Callable[..., Any], v0: np.ndarray, niter: int) -> tuple[np.ndarray, np.ndarray]:
    """Arnoldi procedure for orthonormal Krylov basis construction.

    Parameters
    ----------
    Op : callable
        A function taking a column vector and returning a
        column vector of the same size.

    v0 : np.ndarray
        Starting vector of the Arnoldi process (1D).

    niter : int
        Number of iterations. The Krylov subspace will
        be niter+1 dimensional.

    Returns
    -------
    V : np.ndarray
        Complex matrix with orthonormal basis vectors in
        columns, shape (len(v0), niter+1). Truncated to the
        completed invariant subspace on exact breakdown.

    H : np.ndarray
        Extended Hessenberg matrix, shape (niter+1, niter).
        Truncated to a square block on exact breakdown.
    """

    # Check consistency
    _grumble(Op, v0, niter)

    # Preallocate outputs
    dim = len(v0)
    V = np.zeros((dim, niter + 1), dtype=complex)
    H = np.zeros((niter + 1, niter), dtype=complex)

    # First vector
    V[:, 0] = v0 / np.linalg.norm(v0, 2)

    # Iteration loop
    for n in range(niter):
        # Get the next vector
        V[:, n + 1] = Op(V[:, n])

        # Gram-Schmidt loop
        for k in range(n + 1):
            # Get the scalar product
            H[k, n] = np.vdot(V[:, k], V[:, n + 1])

            # Remove its contribution
            V[:, n + 1] = V[:, n + 1] - H[k, n] * V[:, k]

        # Compute the norm
        H[n + 1, n] = np.linalg.norm(V[:, n + 1], 2)

        # Return if exact Krylov breakdown occurs
        if H[n + 1, n] == 0:
            return V[:, : n + 1], H[: n + 1, : n + 1]

        # Divide out the norm
        V[:, n + 1] = V[:, n + 1] / H[n + 1, n]

    return V, H


def _grumble(Op: Callable[..., Any], v0: np.ndarray, niter: int) -> None:
    """Consistency enforcement for arnoldi inputs."""

    if not callable(Op):
        raise ValueError('Op must be a function handle.')

    if not isinstance(v0, np.ndarray) or v0.ndim != 1:
        raise ValueError('v0 must be a column vector.')

    if not isinstance(niter, (int, np.integer)) or not np.isreal(niter) or niter < 0:
        raise ValueError('niter must be a non-negative real integer.')


# Life cannot just be about solving one sad problem after
# another. There need to be things that inspire you, that
# make you glad to wake up in the morning and be part of
# humanity. That is why we did it.
#
# Elon Musk, about launching his car
# in the general direction of Mars.
