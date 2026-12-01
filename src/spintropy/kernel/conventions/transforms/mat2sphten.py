"""
Converts a 3x3 interaction matrix into the irreducible
spherical tensor notation.

Converts a 3x3 interaction matrix into the irreducible spherical
tensor notation: one rank 0 component, three rank 1 components and
five rank 2 components to the total of nine independent components.
The conventions are matched to Equation (22) of the paper by Len
Mueller:

    http://dx.doi.org/10.1002/cmr.a.20224

The components are listed in the following order:

rank 0: (0,0)
rank 1: (1,1) (1,0) (1,-1)
rank 2: (2,2) (2,1) (2,0) (2,-1) (2,-2)

and are returned as coefficients in front of the corresponding
irreducible spherical tensor operators returned by irr_sph_ten.

Syntax:
    rank0, rank1, rank2 = mat2sphten(M)

Parameters:
    M - 3x3 interaction tensor

Outputs:
    rank0 - a single number giving the coefficient of T(0,0) in
            the spherical tensor expansion.

    rank1 - a length-3 array giving the coefficients of T(1,1),
            T(1,0) and T(1,-1) in the spherical tensor expansion.

    rank2 - a length-5 array giving the coefficients of T(2,2),
            T(2,1), T(2,0), T(2,-1) and T(2,-2) in the spherical
            tensor expansion.

Translated from mat2sphten.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=mat2sphten.m

"""

from __future__ import annotations

import numpy as np
from jaxtyping import Complex, Num

from spintropy import add_citation, isnumeric


@add_citation('Mueller2011', 'Spherical tensor and rotation conventions')
def mat2sphten(
    M: Num[np.ndarray, '3 3'] | None,
) -> tuple[
    int | float | complex | np.integer | np.floating | np.complexfloating,
    Complex[np.ndarray, '3'],
    Complex[np.ndarray, '5'],
]:
    """Converts a 3x3 interaction matrix into irreducible spherical tensor components."""

    # Adapt to empty matrices
    if M is None or (isinstance(M, np.ndarray) and M.size == 0):
        M = np.zeros((3, 3))

    # Check consistency
    _grumble(M)

    # Set result dimensions
    rank1 = np.zeros(3, dtype=complex)
    rank2 = np.zeros(5, dtype=complex)

    # Rank 0 component
    rank0 = np.trace(M) / 3

    # Rank 1 components
    rank1[0] = -(1 / 2) * (M[2, 0] - M[0, 2] - 1j * (M[2, 1] - M[1, 2]))
    rank1[1] = +(1j / np.sqrt(2)) * (M[0, 1] - M[1, 0])
    rank1[2] = -(1 / 2) * (M[2, 0] - M[0, 2] + 1j * (M[2, 1] - M[1, 2]))

    # Rank 2 components
    rank2[0] = +(1 / 2) * (M[0, 0] - M[1, 1] - 1j * (M[0, 1] + M[1, 0]))
    rank2[1] = -(1 / 2) * (M[0, 2] + M[2, 0] - 1j * (M[1, 2] + M[2, 1]))
    rank2[2] = +(1 / np.sqrt(6)) * (2 * M[2, 2] - M[0, 0] - M[1, 1])
    rank2[3] = +(1 / 2) * (M[0, 2] + M[2, 0] + 1j * (M[1, 2] + M[2, 1]))
    rank2[4] = +(1 / 2) * (M[0, 0] - M[1, 1] + 1j * (M[0, 1] + M[1, 0]))

    return rank0, rank1, rank2


def _grumble(M: Num[np.ndarray, '3 3']) -> None:
    """Input validation for mat2sphten."""
    if not isinstance(M, np.ndarray) or not isnumeric(M):
        raise ValueError('the argument must be a real 3x3 matrix.')
    if not np.isrealobj(M):
        # Accept complex arrays with zero imaginary parts
        if np.allclose(M.imag, 0):
            pass
        else:
            raise ValueError('the argument must be a real 3x3 matrix.')
    if M.ndim != 2 or M.shape[0] != 3 or M.shape[1] != 3:
        raise ValueError('the argument must be a real 3x3 matrix.')
