"""
A test of Equation 3 in http://dx.doi.org/10.1002/chem.200902300

Translated from invariants.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from spintropy import add_citation


@add_citation('Chalmers2010', 'Paramagnetic lanthanide 19F probe theory')
def invariants():
    """Relaxation theory invariant identity tests (rhombic and axial)."""

    # Rhombic test
    for n in range(100):
        # Random symmetric matrix
        A = np.random.randn(3, 3)
        A = A + A.T

        # Eigenvalues
        D = np.linalg.eigvalsh(A)
        D = D[np.random.permutation(3)]

        # Axiality and rhombicity
        Ax = 2 * D[2] - (D[0] + D[1])
        Rh = D[0] - D[1]

        # Standard relaxation theory invariant
        P = (Ax**2 + 3 * Rh**2) / 6

        # Neat eigenvalue form
        Q = (2 / 3) * (D[0] ** 2 + D[1] ** 2 + D[2] ** 2 - D[0] * D[1] - D[0] * D[2] - D[1] * D[2])

        # Difference and diagnostics
        if abs(P - Q) > 1e-6:
            raise RuntimeError('Rhombic test failed.')

    # Successful completion message
    print('Rhombic test passed.')

    # Axial test
    for n in range(100):
        # Random axial eigenvalues
        D = np.random.randn(2)
        D = np.array([D[0], D[1], D[1]])

        # Zero trace
        D = D - np.sum(D) / 3

        # Standard invariant
        P = (D[0] - D[1]) ** 2

        # Random shuffle
        D = D[np.random.permutation(3)]

        # Neat invariant
        Q = D[0] ** 2 + D[1] ** 2 + D[2] ** 2 - D[0] * D[1] - D[0] * D[2] - D[1] * D[2]

        # Difference and diagnostics
        if abs(P - Q) > 1e-6:
            raise RuntimeError('Axial test failed.')

    # Successful completion message
    print('Axial test passed.')


if __name__ == '__main__':
    invariants()
