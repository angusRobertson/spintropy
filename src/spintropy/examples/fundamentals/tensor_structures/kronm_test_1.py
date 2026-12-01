"""
Tests for the kron-times-matrix infrastructure.

Translated from kronm_test_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
import time

from spintropy import kronm, num2str


def kronm_test_1():
    """Unit tests for Kronecker product times matrix."""

    # Pick random dimensions
    nmats = np.random.randint(3, 7)
    print(f'number of matrices in Q: {num2str(nmats)}')
    ncols = np.random.randint(1, 21)
    print(f'number of columns in x:  {num2str(ncols)}')
    dims = np.random.randint(2, 5, size=nmats)
    print(f'dims of matrices in Q:   {num2str(dims)}')

    # Generate real Q and x
    Q_terms = []
    Q = np.array([[1.0]])
    for n in range(nmats):
        mat = np.random.randn(dims[n], dims[n])
        Q_terms.append(mat)
        Q = np.kron(Q, mat)
    x = np.random.randn(int(np.prod(dims)), ncols)

    # Compare the results
    t0 = time.time()
    x_a = kronm(Q_terms, x)
    print(f'kronm time:  {num2str(time.time() - t0)} seconds')
    t0 = time.time()
    x_b = Q @ x
    print(f'mtimes time: {num2str(time.time() - t0)} seconds')
    if np.linalg.norm(x_a - x_b, 1) < 1e-6:
        print('Real matrix test PASSED.')
    else:
        raise RuntimeError(f'Real matrix test FAILED, norm(xa-xb)={num2str(np.linalg.norm(x_a - x_b, 1))}')

    # Generate complex Q and x
    Q_terms = []
    Q = np.array([[1.0 + 0j]])
    for n in range(nmats):
        mat = np.random.randn(dims[n], dims[n]) + 1j * np.random.randn(dims[n], dims[n])
        Q_terms.append(mat)
        Q = np.kron(Q, mat)
    x = np.random.randn(int(np.prod(dims)), ncols) + 1j * np.random.randn(int(np.prod(dims)), ncols)

    # Compare the results
    t0 = time.time()
    x_a = kronm(Q_terms, x)
    print(f'kronm time:  {num2str(time.time() - t0)} seconds')
    t0 = time.time()
    x_b = Q @ x
    print(f'mtimes time: {num2str(time.time() - t0)} seconds')
    if np.linalg.norm(x_a - x_b, 1) < 1e-6:
        print('Complex matrix test PASSED.')
    else:
        raise RuntimeError(f'Complex matrix test FAILED, norm(xa-xb)={num2str(np.linalg.norm(x_a - x_b, 1))}')


if __name__ == '__main__':
    kronm_test_1()
