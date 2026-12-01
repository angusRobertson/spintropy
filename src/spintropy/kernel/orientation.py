"""
Anisotropic part of the Hamiltonian for a specific spin system
orientation. Syntax:

                 H = orientation(Q, euler_angles)

Arguments:

  Q             -  rotational basis as returned by
                   hamiltonian() function, a list of lists
                   where Q[r-1] contains rank-r components
                   and Q[r-1][k][m] are sparse matrices

  euler_angles  -  a length-3 array or list specifying Euler
                   angles (radians) relative to the input
                   orientation; a row or a column is read as
                   its three elements

Output:

    H    -    anisotropic part of the Hamiltonian
              for the specified Euler angles

Note: this function may be used in both Hilbert and Liouville
      space because the H -> [H, ] adjoint map is linear.

TODO: efficient sparse summation.

Translated from orientation.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=orientation.m

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from spintropy import wigner


def orientation(Q: list, euler_angles: np.ndarray | list[float]) -> np.ndarray | sps.spmatrix:
    """Builds the anisotropic part of the Hamiltonian for a
    specific orientation defined by Euler angles.

    Parameters
    ----------
    Q : list of list of list
        Rotational basis as returned by hamiltonian(). Q[r-1]
        contains rank-r components, where Q[r-1][k][m] are
        sparse matrices of shape (dim, dim).

    euler_angles : array_like
        Three Euler angles [alpha, beta, gamma] in radians.

    Returns
    -------
    H : scipy.sparse.csc_matrix or numpy.ndarray
        Anisotropic part of the Hamiltonian for the specified
        Euler angles, Hermitianised.
    """

    # Check consistency
    _grumble(Q, euler_angles)

    # Read a row or a column as its three elements, column-major
    if np.ndim(euler_angles) > 1:
        euler_angles = np.ravel(euler_angles, order='F')

    # Get started with zero scalar; sparse addition will promote
    H = 0

    # Loop over the spherical ranks
    for r in range(1, len(Q) + 1):
        # Compute the Wigner matrix
        D = wigner(r, euler_angles[0], euler_angles[1], euler_angles[2])

        # Update the Hamiltonian
        for k in range(2 * r + 1):
            for m in range(2 * r + 1):
                # Only add non-zero contributions
                if sps.issparse(Q[r - 1][k][m]):
                    if Q[r - 1][k][m].nnz > 0:
                        H = H + D[k, m] * Q[r - 1][k][m]
                elif isinstance(Q[r - 1][k][m], np.ndarray):
                    if np.count_nonzero(Q[r - 1][k][m]) > 0:
                        H = H + D[k, m] * Q[r - 1][k][m]

    # Clean up the Hamiltonian by enforcing Hermiticity
    if sps.issparse(H):
        H = (H + H.conj().T) / 2
    elif isinstance(H, np.ndarray):
        H = (H + H.conj().T) / 2

    return H


def _grumble(Q: list, euler_angles: np.ndarray | list[float]) -> None:
    """Consistency enforcement for orientation inputs."""

    # Q must be a list (cell array analogue)
    if not isinstance(Q, list):
        raise ValueError('Q parameter must be a list (cell array).')

    # euler_angles must be a three-element real vector
    euler_angles = np.asarray(euler_angles)
    if not np.isrealobj(euler_angles) or euler_angles.size != 3:
        raise ValueError('euler_angles must be a three-element real vector.')
