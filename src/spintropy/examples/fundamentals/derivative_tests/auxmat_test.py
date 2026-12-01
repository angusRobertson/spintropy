"""
Testing IK's favourite equation numerically - auxiliary
matrix expression against a high-accuracy finite diffe-
rence approximation.

Translated from auxmat_test.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.linalg import norm
from scipy.linalg import expm


def auxmat_test():
    """Auxiliary matrix differentiation test against finite differences."""

    # Random matrices, arbitrary function
    dim = np.random.randint(1, 21)
    f = expm
    A = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
    A = A / norm(A, 2)
    B = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
    B = B / norm(B, 2)
    C = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
    C = C / norm(B, 2)

    # Some weird function and its derivatives
    def L(a, b, c):
        return a * A + c * np.cos(b) * B + (a * c**4) * C + a * b * c * B @ C

    def dL_da(a, b, c):
        return A + (c**4) * C + b * c * B @ C

    def dL_db(a, b, c):
        return -c * np.sin(b) * B + a * c * B @ C

    def dL_dc(a, b, c):
        return np.cos(b) * B + (4 * a * c**3) * C + a * b * B @ C

    # Real coefficients and fourth-order central difference increment
    x = np.random.randn()
    y = np.random.randn()
    z = np.random.randn()
    h = np.finfo(float).eps ** (1 / 5)

    # First parameter
    aux = np.block([[L(x, y, z), dL_da(x, y, z)], [np.zeros((dim, dim)), L(x, y, z)]])
    P = f(aux)
    P = P[:dim, dim : 2 * dim]
    Q = 2 * (f(L(x + h, y, z)) - f(L(x - h, y, z))) / (3 * h) - (f(L(x + 2 * h, y, z)) - f(L(x - 2 * h, y, z))) / (
        12 * h
    )
    if norm(P - Q, 2) / norm(P, 2) > 1e-3:
        raise RuntimeError('differentiation test failed')
    else:
        print('differentiation test passed')

    # Second parameter
    aux = np.block([[L(x, y, z), dL_db(x, y, z)], [np.zeros((dim, dim)), L(x, y, z)]])
    P = f(aux)
    P = P[:dim, dim : 2 * dim]
    Q = 2 * (f(L(x, y + h, z)) - f(L(x, y - h, z))) / (3 * h) - (f(L(x, y + 2 * h, z)) - f(L(x, y - 2 * h, z))) / (
        12 * h
    )
    if norm(P - Q, 2) / norm(P, 2) > 1e-3:
        raise RuntimeError('differentiation test failed')
    else:
        print('differentiation test passed')

    # Third parameter
    aux = np.block([[L(x, y, z), dL_dc(x, y, z)], [np.zeros((dim, dim)), L(x, y, z)]])
    P = f(aux)
    P = P[:dim, dim : 2 * dim]
    Q = 2 * (f(L(x, y, z + h)) - f(L(x, y, z - h))) / (3 * h) - (f(L(x, y, z + 2 * h)) - f(L(x, y, z - 2 * h))) / (
        12 * h
    )
    if norm(P - Q, 2) / norm(P, 2) > 1e-3:
        raise RuntimeError('differentiation test failed')
    else:
        print('differentiation test passed')


if __name__ == '__main__':
    auxmat_test()
