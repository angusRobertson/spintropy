"""
A simple test of ttclass object arithmetic.

Translated from ttrain_test_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    d.savostyanov@soton.ac.uk

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np

from spintropy import TtClass


def ttrain_test_1():
    """Test of tensor train class arithmetic operations."""

    # Create a bunch of matrices
    A = np.array(
        [[17, 24, 1, 8, 15], [23, 5, 7, 14, 16], [4, 6, 13, 20, 22], [10, 12, 19, 21, 3], [11, 18, 25, 2, 9]],
        dtype=float,
    )
    A = A / np.linalg.norm(A, 2)
    B = np.random.randn(20, 20)
    B = B / np.linalg.norm(B, 2)
    C = 1j * np.random.rand(15, 15)
    C = C / np.linalg.norm(C, 2)

    # Make their Kronecker product
    P = TtClass(1, [[A], [B], [C]], 0)

    # Compute a function in TT
    P_TT = (P @ P + 3 * P).full()

    # Compute the usual way
    P_dense = np.kron(A, np.kron(B, C))
    P_US = P_dense @ P_dense + 3 * P_dense

    # Compare results
    if np.linalg.norm(P_TT - P_US, 1) < 100 * np.finfo(float).eps:
        print('Test passed.')
    else:
        raise RuntimeError('Test failed.')


if __name__ == '__main__':
    ttrain_test_1()
