"""
Liouvillian symmetrization for a radical pair with four
equivalent nuclei under the S4 permutation group.

Translated from symmetry_1.m

MATLAB implementation author(s):

    ilya.kuprov@weizmann.ac.il

Python implementation author(s):

    angus.robertson@chem.lu.se

"""

import numpy as np
from scipy import sparse

from spintropy import assume, basis, create, hamiltonian, kfigure, ktitle, mt2hz, scale_figure, spinach_capture
from spintropy.matlab.spy import spy

import matplotlib.pyplot as plt


def symmetry_1():
    """Liouvillian symmetrization under S4 permutation group."""

    # Magnetic field
    sys = {}
    sys['magnet'] = 0

    # Spin system
    sys['isotopes'] = ['E', 'E', '1H', '1H', '1H', '1H']

    # Basis set
    bas = {}
    bas['formalism'] = 'sphten-liouv'
    bas['approximation'] = 'none'
    bas['sym_spins'] = [[2, 3, 4, 5]]
    bas['sym_group'] = ['S4']
    bas['sym_a1g_only'] = 0

    # Interactions
    inter = {}
    inter['zeeman'] = {'scalar': [2.002, 2.002, 0, 0, 0, 0]}
    coupling_mt = np.array(
        [
            [0, 0, 0.295, 0.295, 0.295, 0.295],
            [0, 0, 0, 0, 0, 0],
            [0.295, 0, 0, 0, 0, 0],
            [0.295, 0, 0, 0, 0, 0],
            [0.295, 0, 0, 0, 0, 0],
            [0.295, 0, 0, 0, 0, 0],
        ]
    )
    inter['coupling'] = {'scalar': mt2hz(coupling_mt).tolist()}

    # Spinach housekeeping
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, bas)

    # Assumptions
    spin_system = assume(spin_system, 'labframe')

    # Hamiltonian superoperator
    H, _ = hamiltonian(spin_system)

    # Symmetry factorization
    projectors = [irr['projector'] for irr in spin_system['bas']['irrep']]
    S = sparse.hstack(projectors)

    # Plotting
    kfigure()
    scale_figure(np.array([1.5, 1]))

    # Sparsity pattern of the original Liouvillian
    plt.subplot(1, 2, 1)
    spy(abs(H) > 1e3)
    ktitle('Original Liouvillian')

    # Sparsity pattern of the symmetrised Liouvillian, with the irrep boundaries
    plt.subplot(1, 2, 2)
    spy(abs(S.conj().T @ H @ S) > 1e3)
    ktitle('Symmetrised Liouvillian')
    plt.axvline(x=560, color='k', linewidth=0.5)
    plt.axhline(y=560, color='k', linewidth=0.5)
    plt.axvline(x=1216, color='k', linewidth=0.5)
    plt.axhline(y=1216, color='k', linewidth=0.5)
    plt.axvline(x=1936, color='k', linewidth=0.5)
    plt.axhline(y=1936, color='k', linewidth=0.5)
    plt.show()

    spinach_capture(H=H)


if __name__ == '__main__':
    symmetry_1()
