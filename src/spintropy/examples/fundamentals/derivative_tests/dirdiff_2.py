"""
Test of matrix exponential differentiation of second order
Magnus product quadrature (trapdiff) with the result com-
pared to the central finite difference derivative. General
coherent + non-symmetric dissipative case is tested.

Translated from dirdiff_2.m

MATLAB implementation author(s):

    u.rasulov@soton.ac.uk
    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.linalg import norm
from scipy.linalg import expm

from spintropy import trapdiff
from spintropy.examples.fundamentals.derivative_tests.dirdiff_test_system import dirdiff_test_system


def dirdiff_2():
    """Trapezium integrator derivative test against finite differences."""

    # Formalisms to test
    formalisms = ['sphten-liouv', 'zeeman-liouv', 'zeeman-hilb']

    # Loop over formalisms, this only exercises test system construction:
    # the derivative test below runs on random matrices and is formalism-blind
    for formalism in formalisms:
        # Get the Spinach object
        spin_system = dirdiff_test_system(formalism)[0]

        # Left and right drift generators, dissipative
        Hd = [
            np.random.randn(50, 50) + 1j * np.random.randn(50, 50),
            np.random.randn(50, 50) + 1j * np.random.randn(50, 50),
        ]

        # Control operator
        Hc = np.random.randn(50, 50) + 1j * np.random.randn(50, 50)

        # A reasonable time step estimate
        dt = np.mean([1 / norm(Hd[0], 2), 1 / norm(Hd[1], 2)])

        # Reasonable controls
        cL = 0.1 * np.random.randn() * norm(Hd[0], 2)
        cR = 0.1 * np.random.randn() * norm(Hd[1], 2)

        # Get analytical derivatives
        DL_anl, DR_anl = trapdiff(spin_system, Hd, Hc, dt, cL, cR)

        # Get numerical derivatives
        dc = np.finfo(float).eps ** (1 / 3)
        H_dir_L = (1 / 2) * Hc + 1j * dt * (np.sqrt(3) / 12) * (Hc @ Hd[1] - Hd[1] @ Hc)
        H_dir_R = (1 / 2) * Hc + 1j * dt * (np.sqrt(3) / 12) * (Hd[0] @ Hc - Hc @ Hd[0])
        H = (Hd[0] + Hd[1]) / 2 + cL * H_dir_L + cR * H_dir_R
        DL_num = (expm(-1j * dt * (H + dc * H_dir_L)) - expm(-1j * dt * (H - dc * H_dir_L))) / (2 * dc)
        DR_num = (expm(-1j * dt * (H + dc * H_dir_R)) - expm(-1j * dt * (H - dc * H_dir_R))) / (2 * dc)

        # Test analytical against finite difference
        if (norm(DL_anl - DL_num, 2) < 10 * np.sqrt(np.finfo(float).eps)) and (
            norm(DR_anl - DR_num, 2) < 10 * np.sqrt(np.finfo(float).eps)
        ):
            print('trapezium quadrature derivative test passed')
        else:
            raise RuntimeError('trapezium quadrature derivative test failed')


if __name__ == '__main__':
    dirdiff_2()
