"""
Unit tests for the polyadic object.

Translated from polyadic_test_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy import sparse

from spintropy import Polyadic, bootstrap, step
from spintropy.kernel.overloads.polyadic.ctranspose import ctranspose as polyadic_ctranspose
from spintropy.kernel.overloads.polyadic.full import full as polyadic_full
from spintropy.kernel.overloads.polyadic.inflate import inflate as polyadic_inflate
from spintropy.kernel.overloads.polyadic.kron import kron as polyadic_kron
from spintropy.kernel.overloads.polyadic.prefix import prefix as polyadic_prefix
from spintropy.kernel.overloads.polyadic.size import size as polyadic_size
from spintropy.kernel.overloads.polyadic.suffix import suffix as polyadic_suffix


def polyadic_test_1():
    """Unit tests for the polyadic object."""

    # Get random complex matrices
    a = np.random.randn(7, 7) + 1j * np.random.randn(7, 7)
    b = np.random.randn(1, 1) + 1j * np.random.randn(1, 1)
    c = _sprandn(9, 9, 0.1) + 1j * _sprandn(9, 9, 0.1)

    # Get a random complex vector
    v = np.random.randn(7 * 9, 1) + 1j * np.random.randn(7 * 9, 1)

    # Normalise everything
    a = a / np.linalg.norm(a, 2)
    b = b / np.linalg.norm(b, 2)
    c = c / np.linalg.norm(c.toarray(), 2)
    v = v / np.linalg.norm(v, 2)

    # Create the polyadic
    P = Polyadic([[Polyadic([[a, b]]), c], [a, b, c]])

    # Add prefixes and suffixes
    dims = polyadic_size(P)
    p1 = np.random.randn(*dims) + 1j * np.random.randn(*dims)
    p1 = p1 / np.linalg.norm(p1, 2)
    p2 = np.random.randn(*dims) + 1j * np.random.randn(*dims)
    p2 = p2 / np.linalg.norm(p2, 2)
    s1 = np.random.randn(*dims) + 1j * np.random.randn(*dims)
    s1 = s1 / np.linalg.norm(s1, 2)
    s2 = np.random.randn(*dims) + 1j * np.random.randn(*dims)
    s2 = s2 / np.linalg.norm(s2, 2)
    P = polyadic_prefix(p2, P)
    P = polyadic_prefix(p1, P)
    P = polyadic_suffix(P, s1)
    P = polyadic_suffix(P, s2)

    # Reference matrix
    M = 2 * p1 @ p2 @ np.kron(a, np.kron(b, c.toarray())) @ s1 @ s2

    # Create-inflate test
    if (np.linalg.norm(M - _dense(polyadic_inflate(P)), 1) < 1e-14) and (
        np.linalg.norm(M - polyadic_full(P), 1) < 1e-14
    ):
        print('Create-inflate test PASSED.')
    else:
        raise RuntimeError('Create-inflate test FAILED.')

    # Matrix-vector test
    Pv = P @ v
    vP = v.conj().T @ P
    Mv = M @ v
    vM = v.conj().T @ M
    if (np.linalg.norm(Pv - Mv, 1) < 1e-14) and (np.linalg.norm((vP - vM).ravel(), 1) < 1e-14):
        print('Matrix-vector test PASSED.')
    else:
        raise RuntimeError('Matrix-vector test FAILED.')

    # Addition test 1
    difference = P - P
    if (np.linalg.norm(_dense(polyadic_inflate(difference)), 1) < 1e-14) and (
        np.linalg.norm(polyadic_full(difference), 1) < 1e-14
    ):
        print('Addition test 1 PASSED.')
    else:
        raise RuntimeError('Addition test 1 FAILED.')

    # Addition test 2
    combination = 2 * P + P * 3
    if (np.linalg.norm(_dense(polyadic_inflate(combination)) - 5 * M, 1) < 1e-14) and (
        np.linalg.norm(polyadic_full(combination) - 5 * M, 1) < 1e-14
    ):
        print('Addition test 2 PASSED.')
    else:
        raise RuntimeError('Addition test 2 FAILED.')

    # Conjugate-transpose test 1
    if np.linalg.norm(P @ v - (v.conj().T @ polyadic_ctranspose(P)).conj().T) < 1e-14:
        print('Conjugate-transpose test 1 PASSED.')
    else:
        raise RuntimeError('Conjugate-transpose test 1 FAILED.')

    # Conjugate-transpose test 2
    if (
        np.linalg.norm(_dense(polyadic_inflate(P)).conj().T @ v - _dense(polyadic_inflate(polyadic_ctranspose(P))) @ v)
        < 1e-14
    ):
        print('Conjugate-transpose test 2 PASSED.')
    else:
        raise RuntimeError('Conjugate-transpose test 2 FAILED.')

    # Size test
    if np.linalg.norm(np.array(polyadic_inflate(P).shape) - np.array(polyadic_size(P))) < 1e-14:
        print('Size test PASSED.')
    else:
        raise RuntimeError('Size test FAILED.')

    # Kron test 1
    K = np.random.randn(2, 2) + 1j * np.random.randn(2, 2)
    K = K / np.linalg.norm(K, 2)
    inflated = _dense(polyadic_inflate(P))
    if (np.linalg.norm(np.kron(inflated, K) - _dense(polyadic_inflate(polyadic_kron(P, K))), 1) < 1e-14) and (
        np.linalg.norm(np.kron(K, inflated) - _dense(polyadic_inflate(polyadic_kron(K, P))), 1) < 1e-14
    ):
        print('Kron test 1 PASSED.')
    else:
        raise RuntimeError('Kron test 1 FAILED.')

    # Kron test 2
    K = Polyadic(
        [
            [np.random.randn(2, 2) + 1j * np.random.randn(2, 2), np.random.randn(2, 2) + 1j * np.random.randn(2, 2)],
            [np.random.randn(2, 2) + 1j * np.random.randn(2, 2), np.random.randn(2, 2) + 1j * np.random.randn(2, 2)],
        ]
    )
    K = (1 / np.linalg.norm(polyadic_full(K), 2)) * K
    if (
        np.linalg.norm(np.kron(polyadic_full(K), inflated) - _dense(polyadic_inflate(polyadic_kron(K, P))), 1) < 1e-14
    ) and (
        np.linalg.norm(np.kron(inflated, polyadic_full(K)) - _dense(polyadic_inflate(polyadic_kron(P, K))), 1) < 1e-14
    ):
        print('Kron test 2 PASSED.')
    else:
        raise RuntimeError('Kron test 2 FAILED.')

    # Step test
    spin_system = bootstrap('hush')
    dt = 1 / np.linalg.norm(M, 1)
    v1 = step(spin_system, P, v, dt)
    v2 = step(spin_system, M, v, dt)
    if np.linalg.norm(v1 - v2) < 1e-12:
        print('Step test PASSED.')
    else:
        raise RuntimeError('Step test FAILED.')


def _sprandn(rows, cols, density):
    """A sparse matrix with normally distributed nonzeros, standing in for sprandn."""

    # The nonzeros are drawn from the standard normal distribution
    # DIV: ff77fdd0d74aad6f19e573
    return sparse.random(rows, cols, density=density, format='csc', data_rvs=np.random.randn)


def _dense(matrix):
    """Full form of the sparse or full matrix an inflate returns."""

    # A sparse matrix is opened up, and a full matrix stays as it is
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


if __name__ == '__main__':
    polyadic_test_1()
