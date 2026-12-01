"""
Internal consistency of Blicharski invariants and their
polarisation relationships with inner products of irre-
ducible spherical tensor coefficients, second rank.

Translated from blinv_test.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import mat2sphten, blinv, blprod


def blinv_test():
    """Blicharski invariant internal consistency test."""

    # Random tensors
    A = np.random.rand(3, 3)
    B = np.random.rand(3, 3)

    # Spherical expansions
    _, _, Phi_A = mat2sphten(A)
    _, _, Phi_B = mat2sphten(B)

    # Blicharski invariants
    _, Dsq_A = blinv(A)
    _, Dsq_B = blinv(B)
    _, X_AB = blprod(A, B)

    # Blicharski against Phi products, rank 2 self
    DA = (Phi_A[2] ** 2 - 2 * Phi_A[1] * Phi_A[3] + 2 * Phi_A[0] * Phi_A[4]) - (2 / 3) * Dsq_A
    DB = (Phi_B[2] ** 2 - 2 * Phi_B[1] * Phi_B[3] + 2 * Phi_B[0] * Phi_B[4]) - (2 / 3) * Dsq_B
    if (abs(DA) > 10 * np.finfo(float).eps) or (abs(DB) > 10 * np.finfo(float).eps):
        raise RuntimeError('Test 1 failed.')
    else:
        print('Test 1 passed.')

    # Blicharski against Phi product, rank 2 cross
    D_AB = (
        Phi_A[0] * Phi_B[4] - Phi_A[1] * Phi_B[3] + Phi_A[2] * Phi_B[2] - Phi_A[3] * Phi_B[1] + Phi_A[4] * Phi_B[0]
    ) - (2 / 3) * X_AB
    if abs(D_AB) > 10 * np.finfo(float).eps:
        raise RuntimeError('Test 2 failed.')
    else:
        print('Test 2 passed.')


if __name__ == '__main__':
    blinv_test()
