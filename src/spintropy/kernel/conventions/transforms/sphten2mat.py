"""
Converts irreducible spherical tensor components into a
3x3 interaction matrix.

Converts the nine components of the irreducible spherical tensor
representation of an interaction tensor into the Cartesian
representation with a 3x3 matrix. The conventions are matched to
Equation (18) of the paper by Len Mueller:

    http://dx.doi.org/10.1002/cmr.a.20224

Spherical tensor components should be listed in the following order:

rank 0: (0,0)
rank 1: (1,1) (1,0) (1,-1)
rank 2: (2,2) (2,1) (2,0) (2,-1) (2,-2)

and should be supplied as coefficients in front of the corresponding
irreducible spherical tensor operators returned by irr_sph_ten.

Syntax:
    M = sphten2mat(rank0, rank1, rank2)

Parameters:
    rank0 - a single number giving the coefficient of T(0,0) in
            the spherical tensor expansion.

    rank1 - a length-3 array giving the coefficients of T(1,1),
            T(1,0) and T(1,-1) in the spherical tensor expansion.

    rank2 - a length-5 array giving the coefficients of T(2,2),
            T(2,1), T(2,0), T(2,-1) and T(2,-2) in the spherical
            tensor expansion.

Outputs:
    M - 3x3 interaction tensor

Translated from sphten2mat.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

Documentation:
https://spindynamics.org/wiki/index.php?title=sphten2mat.m

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation


@add_citation('Mueller2011', 'Spherical tensor and rotation conventions')
def sphten2mat(
    rank0: int | float | complex | np.number | list | np.ndarray | None,
    rank1: list | np.ndarray | None = None,
    rank2: list | np.ndarray | None = None,
) -> np.ndarray:
    """Converts irreducible spherical tensor components into a 3x3 matrix."""

    # Check the input
    _grumble(rank0, rank1, rank2)

    # Preallocate the answer
    # DIV: b78fd980aad02c112a76d6
    M = np.zeros((3, 3), dtype=complex)

    # Rank 0 component
    if rank0 is not None and np.size(rank0) > 0:
        M = M + np.ravel(rank0)[0] * np.eye(3, dtype=complex)

    # Rank 1 components
    if rank1 is not None and np.size(rank1) > 0:
        rank1 = np.ravel(rank1, order='F')
        M = M - (1 / 2) * np.array([[0, 0, -1], [0, 0, -1j], [1, 1j, 0]], dtype=complex) * rank1[0]
        M = M + (1 / np.sqrt(2)) * np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=complex) * rank1[1]
        M = M - (1 / 2) * np.array([[0, 0, -1], [0, 0, 1j], [1, -1j, 0]], dtype=complex) * rank1[2]

    # Rank 2 components
    if rank2 is not None and np.size(rank2) > 0:
        rank2 = np.ravel(rank2, order='F')
        M = M + (1 / 2) * np.array([[1, 1j, 0], [1j, -1, 0], [0, 0, 0]], dtype=complex) * rank2[0]
        M = M - (1 / 2) * np.array([[0, 0, 1], [0, 0, 1j], [1, 1j, 0]], dtype=complex) * rank2[1]
        M = M + (1 / np.sqrt(6)) * np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 2]], dtype=complex) * rank2[2]
        M = M + (1 / 2) * np.array([[0, 0, 1], [0, 0, -1j], [1, -1j, 0]], dtype=complex) * rank2[3]
        M = M + (1 / 2) * np.array([[1, -1j, 0], [-1j, -1, 0], [0, 0, 0]], dtype=complex) * rank2[4]

    return M


def _grumble(
    rank0: int | float | complex | np.number | list | np.ndarray | None,
    rank1: list | np.ndarray | None,
    rank2: list | np.ndarray | None,
) -> None:
    """Input validation for sphten2mat."""
    for rank in (rank0, rank1, rank2):
        if rank is not None and not np.issubdtype(np.asarray(rank).dtype, np.number):
            raise ValueError('all inputs must be vectors.')
    if rank0 is not None and np.size(rank0) != 1 and np.size(rank0) != 0:
        raise ValueError('the first input must either be empty or have exactly one element.')
    if rank1 is not None and np.size(rank1) != 3 and np.size(rank1) != 0:
        raise ValueError('the second input must either be empty or have exactly three elements.')
    if rank2 is not None and np.size(rank2) != 5 and np.size(rank2) != 0:
        raise ValueError('the third input must either be empty or have exactly five elements.')
