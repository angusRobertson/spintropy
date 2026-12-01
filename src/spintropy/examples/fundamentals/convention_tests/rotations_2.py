"""
A rotations test comparing the Hamiltonians for a manually rotated (at
the interaction specification level) spin system with the Hamiltonian
that has been rotated using Spinach operator rotation functionality.

Translated from rotations_2.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il
    john.price@colorado.edu

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

from __future__ import annotations

import numpy as np
from numpy.linalg import norm

from spintropy import create, basis, assume, hamiltonian, orientation, euler2dcm, report, num2str


def rotations_2():
    """Rotation test: kernel-level vs input-level Hamiltonian rotation."""

    # Generate random matrices
    shift_tensor_a = np.random.randn(3, 3)
    shift_tensor_b = np.random.randn(3, 3)
    coupl_tensor_a = 100 * np.random.randn(3, 3)

    # == Kernel level rotation ==

    # Magnet field
    sys = {}
    sys['magnet'] = 14.1

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # A pair of spins at a distance, A
    sys['isotopes'] = ['1H', '15N']
    inter = {}
    inter['zeeman'] = {'matrix': [shift_tensor_a, shift_tensor_b]}
    inter['coordinates'] = [np.array([0.7, 0.8, 0.9]), np.array([1.5, 2.5, 3.5])]
    inter['coupling'] = {'matrix': [[None, coupl_tensor_a], [None, None]]}

    # Spinach housekeeping, A
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Hamiltonian, A
    H, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
    H_A = H + orientation(Q, [1.0, 2.0, 3.0])

    # == Input level rotation ==

    # Magnet field
    sys = {}
    sys['magnet'] = 14.1

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'

    # A pair of spins at a distance, B
    sys['isotopes'] = ['1H', '15N']
    R = euler2dcm([1.0, 2.0, 3.0])
    inter = {}
    inter['zeeman'] = {'matrix': [R @ shift_tensor_a @ R.T, R @ shift_tensor_b @ R.T]}
    inter['coordinates'] = [np.array([0.7, 0.8, 0.9]) @ R.T, np.array([1.5, 2.5, 3.5]) @ R.T]
    inter['coupling'] = {'matrix': [[None, R @ coupl_tensor_a @ R.T], [None, None]]}

    # Spinach housekeeping, B
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Hamiltonian, B
    H, Q = hamiltonian(assume(spin_system, 'labframe'), compute_aniso=True)
    H_B = H + orientation(Q, [0.0, 0.0, 0.0])

    # == Comparison ==

    # Norm of the residual
    resnorm = norm(H_A - H_B, 1)

    # Display the diagnostics
    if resnorm > 1e-3:
        raise RuntimeError('rotation test failed, residual norm ' + num2str(resnorm))
    else:
        report(spin_system, 'rotation test passed, ' + num2str(resnorm))


if __name__ == '__main__':
    rotations_2()
