"""
Verification of expmint2 against numerical integration.

Translated from expmint2_test.m

MATLAB implementation author(s):

    aditya.dev@weizmann.ac.il
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
from scipy.integrate import quad_vec

from spintropy import bootstrap, expmint2


def expmint2_test():
    """Verification of expmint2 against numerical integration."""

    # Random dimension and upper limit
    n = 10 + np.random.randint(1, 6)
    ul = np.random.randint(1, 11) + np.random.rand()

    # Generate random matrices
    A = np.random.rand(n, n) + 1j * np.random.rand(n, n)
    A = (A + A.conj().T) / 2
    C = np.random.rand(n, n) + 1j * np.random.rand(n, n)
    C = (C + C.conj().T) / 2
    E = np.random.rand(n, n) + 1j * np.random.rand(n, n)
    E = (E + E.conj().T) / 2
    B = np.random.rand(n, n) + 1j * np.random.rand(n, n)
    D = np.random.rand(n, n) + 1j * np.random.rand(n, n)

    # Bootstrap Spinach
    spin_system = bootstrap()

    # Call Spinach function
    int_spinach = expmint2(spin_system, A, B, C, D, E, ul)

    # Inner integrand and its integral
    def fun_inner(x):
        return sla.expm(1j * C * x) @ D @ sla.expm(-1j * E * x)

    def int_inner(t):
        return sla.expm(-1j * C * t) @ _integral(fun_inner, 0, t)

    # Outer integrand and its integral
    def fun_outer(t):
        return sla.expm(1j * A * t) @ B @ int_inner(t)

    def int_outer(T):
        return sla.expm(-1j * A * T) @ _integral(fun_outer, 0, T)

    # Call the reference integrator
    int_matlab = int_outer(ul)

    # Test the error norm
    norm_diff = _fro_norm(int_spinach - int_matlab)

    # KEEP: 09686adfb74a623e43ce8c
    norm_comp = max([_fro_norm(int_spinach), _fro_norm(int_spinach)])

    # Report the verdict
    if norm_diff / norm_comp > 10 * n * np.finfo(float).eps:
        raise RuntimeError('double exponential integral test FAILED.')
    else:
        print('double exponential integral test PASSED.')


def _integral(integrand, lower, upper):
    """Array-valued adaptive quadrature."""

    # Absolute tolerance 1e-10 and relative tolerance 1e-6
    # DIV: 0202847689aa942c3eb51c
    value, _ = quad_vec(integrand, lower, upper, epsabs=1e-10, epsrel=1e-6, norm='max')

    return value


def _fro_norm(matrix):
    """Frobenius norm of a dense or sparse matrix."""

    # Sparse operands need the sparse norm, which np.linalg.norm does not provide
    # DIV: 66e004107e0040af16aeed
    if sps.issparse(matrix):
        return sps.linalg.norm(matrix, 'fro')

    # Dense operands, np.matrix included, which sparse-minus-dense can produce
    return np.linalg.norm(np.asarray(matrix), 'fro')


if __name__ == '__main__':
    expmint2_test()
