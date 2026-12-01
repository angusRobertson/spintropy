"""
Test of the reverse decomposition of
spin-1 Hamiltonians.

Translated from nqi_test.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.linalg import norm

from spintropy import ham2nqi, remtrace, create, basis, assume, hamiltonian, orientation, operator


def nqi_test():
    """Quadrupolar Hamiltonian reverse decomposition test."""

    # Get random test Hamiltonian
    H_T = np.random.randn(3, 3) + 1j * np.random.randn(3, 3)
    H_T = H_T + H_T.conj().T
    H_T = remtrace(H_T)

    # Translate back
    omega, Q = ham2nqi(H_T)

    # Set up Spinach
    sys = {}
    sys['magnet'] = 0
    sys['isotopes'] = ['14N']
    inter = {}
    inter['coupling'] = {'matrix': [[Q / (2 * np.pi)]]}
    bas = {}
    bas['formalism'] = 'zeeman-hilb'
    bas['approximation'] = 'none'
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Re-build using Spinach functionality
    spin_system = assume(spin_system, 'labframe')
    H_iso, H_aniso = hamiltonian(spin_system, compute_aniso=True)
    H_S = H_iso + orientation(H_aniso, [0, 0, 0])
    H_S = H_S + omega[0] * operator(spin_system, 'Lx', '14N')
    H_S = H_S + omega[1] * operator(spin_system, 'Ly', '14N')
    H_S = H_S + omega[2] * operator(spin_system, 'Lz', '14N')

    # Compare the matrices
    if norm(H_T - H_S, 2) > 1e-6 * norm(H_T + H_S, 2):
        raise RuntimeError('Quadrupolar reconstruction test FAILED.')
    else:
        print('Quadrupolar reconstruction test PASSED.')


if __name__ == '__main__':
    nqi_test()
