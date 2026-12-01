"""
Test of matrix exponential differentiation routines. Analytical
derivatives are compared to central finite differences.

Translated from dirdiff_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.linalg import norm as npnorm

from spintropy import dirdiff, propagator
from spintropy.examples.fundamentals.derivative_tests.dirdiff_test_system import dirdiff_test_system


def dirdiff_1():
    """Matrix exponential directional derivative test."""

    # Formalisms to test
    formalisms = ['sphten-liouv', 'zeeman-liouv', 'zeeman-hilb']

    # Loop over formalisms, this only exercises test system construction: the derivative
    # test below runs on random matrices and is formalism-blind
    for formalism in formalisms:
        # Get the Spinach object
        spin_system = dirdiff_test_system(formalism)[0]

        # Random Hamiltonian
        H = np.random.randn(5, 5) + 1j * np.random.randn(5, 5)
        H = (H + H.conj().T) / 2

        # Random direction operators
        A = np.random.randn(5, 5) + 1j * np.random.randn(5, 5)
        A = (A + A.conj().T) / 20
        B = np.random.randn(5, 5) + 1j * np.random.randn(5, 5)
        B = (B + B.conj().T) / 20

        # First derivative, numerical
        h = np.finfo(float).eps ** (1 / 3)
        D_num = (propagator(spin_system, H + h * A, 1) - propagator(spin_system, H - h * A, 1)) / (2 * h)

        # First derivative, analytical
        D_anl = dirdiff(spin_system, H, A, 1, 2)

        # Test the first derivative
        if npnorm(D_num - D_anl[1], 2) / npnorm(D_num, 2) > 1e-5:
            raise RuntimeError('first derivative test failed')
        else:
            print('first derivative test passed')

        # Second derivative, numerical
        D_num = (
            propagator(spin_system, H + 1e-3 * A + 1e-3 * B, 1)
            - propagator(spin_system, H + 1e-3 * A - 1e-3 * B, 1)
            - propagator(spin_system, H - 1e-3 * A + 1e-3 * B, 1)
            + propagator(spin_system, H - 1e-3 * A - 1e-3 * B, 1)
        ) / 4e-6

        # Second derivative, analytical
        P = dirdiff(spin_system, H, [A, B], 1, 3)
        Q = dirdiff(spin_system, H, [B, A], 1, 3)
        D_anl = (P[2] + Q[2]) / 2

        # Test the second derivative
        if npnorm(D_num - D_anl, 2) / npnorm(D_num, 2) > 1e-3:
            raise RuntimeError('second derivative test failed')
        else:
            print('second derivative test passed')


if __name__ == '__main__':
    dirdiff_1()
